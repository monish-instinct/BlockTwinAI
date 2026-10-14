// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";
import {DecisionRegistry} from "./DecisionRegistry.sol";

/// @title VeriTwin EvidenceRegistry (module M11)
/// @notice Execution evidence for committed plans. Every hour the execution monitor builds a
///         Merkle root over that hour's evidence leaves
///         keccak256(keccak256(abi.encode(bytes32 planId, uint16 t, int64[6] uApplied, int64[3] y,
///         int64[3] dev, bool pass))) and the gate attests it here. Deviations beyond the band are
///         reported as they happen. Roles are read from the DecisionRegistry (single source of
///         truth): attest and reportDeviation need its GATE_ROLE.
/// @dev    One attestation per (planId, hourIndex); attestations are immutable.
contract EvidenceRegistry {
    struct Attestation {
        bytes32 evidenceRoot;  // Merkle root over the hour's evidence leaves
        uint16 nSteps;         // evidence leaves in the hour (4 for 15-minute steps)
        uint16 nOutOfBand;     // leaves with pass == false
        uint64 attestedAt;     // block.timestamp
        address attester;
    }

    DecisionRegistry public immutable registry;

    mapping(bytes32 planId => mapping(uint16 hourIndex => Attestation)) private _attestations;
    mapping(bytes32 planId => uint16) public attestationCount;
    mapping(bytes32 planId => uint32) public deviationCount;

    event EvidenceAttested(
        bytes32 indexed planId,
        uint16 indexed hourIndex,
        bytes32 evidenceRoot,
        uint16 nSteps,
        uint16 nOutOfBand,
        address indexed attester
    );
    event DeviationDetected(
        bytes32 indexed planId, uint16 step, int64 magnitudeMilli, address indexed reporter
    );

    error UnknownPlan(bytes32 planId);
    error Unauthorized(address account);
    error AlreadyAttested(bytes32 planId, uint16 hourIndex);
    error InvalidEvidence();

    constructor(DecisionRegistry registry_) {
        registry = registry_;
    }

    modifier onlyGate() {
        if (!registry.hasRole(registry.GATE_ROLE(), msg.sender)) revert Unauthorized(msg.sender);
        _;
    }

    /// @notice Attest one hour of execution evidence for an existing plan.
    /// @param hourIndex hour of the plan day, 0..23.
    /// @param nSteps number of evidence leaves under `evidenceRoot` (> 0).
    /// @param nOutOfBand number of those leaves outside the committed band (<= nSteps).
    function attest(
        bytes32 planId,
        uint16 hourIndex,
        bytes32 evidenceRoot,
        uint16 nSteps,
        uint16 nOutOfBand
    ) external onlyGate {
        if (!registry.planExists(planId)) revert UnknownPlan(planId);
        if (evidenceRoot == bytes32(0) || nSteps == 0 || nOutOfBand > nSteps || hourIndex >= 24) {
            revert InvalidEvidence();
        }
        Attestation storage a = _attestations[planId][hourIndex];
        if (a.evidenceRoot != bytes32(0)) revert AlreadyAttested(planId, hourIndex);
        a.evidenceRoot = evidenceRoot;
        a.nSteps = nSteps;
        a.nOutOfBand = nOutOfBand;
        a.attestedAt = uint64(block.timestamp);
        a.attester = msg.sender;
        attestationCount[planId] += 1;
        emit EvidenceAttested(planId, hourIndex, evidenceRoot, nSteps, nOutOfBand, msg.sender);
    }

    /// @notice Report a measured deviation outside the committed band at plan step `step`.
    /// @param magnitudeMilli deviation magnitude in fixed point (value x 1000, units of the
    ///        deviating signal, e.g. kW for p_grid_kw or fraction for SOC).
    function reportDeviation(bytes32 planId, uint16 step, int64 magnitudeMilli) external onlyGate {
        if (!registry.planExists(planId)) revert UnknownPlan(planId);
        deviationCount[planId] += 1;
        emit DeviationDetected(planId, step, magnitudeMilli, msg.sender);
    }

    function getAttestation(bytes32 planId, uint16 hourIndex)
        external
        view
        returns (Attestation memory)
    {
        return _attestations[planId][hourIndex];
    }

    /// @notice Value-level evidence check: the leaf keccak256(keccak256(abi.encode(planId, t,
    ///         uApplied, y, dev, pass))) is computed on chain, binding it to `planId`, so an
    ///         internal node or the hour root can never pass as a leaf (second-preimage safe).
    ///         There is deliberately no public entry point taking a caller-supplied leaf hash.
    ///         An empty proof is accepted only for a one-leaf hour (nSteps == 1).
    /// @param t        absolute 15-minute step index of the day.
    /// @param uApplied applied setpoints x 1000.
    /// @param y        measured (p_grid_kw, tes_soc, bat_soc) x 1000.
    /// @param dev      |y - yhat| x 1000.
    /// @param pass     all(dev <= band).
    function verifyEvidence(
        bytes32 planId,
        uint16 hourIndex,
        uint16 t,
        int64[6] calldata uApplied,
        int64[3] calldata y,
        int64[3] calldata dev,
        bool pass,
        bytes32[] calldata proof
    ) external view returns (bool) {
        return _verifyLeaf(
            planId, hourIndex, evidenceLeafHash(planId, t, uApplied, y, dev, pass), proof
        );
    }

    /// @dev Leaf-HASH level fold against the attested hourly root. Private: it cannot tell a
    ///      leaf from an internal node, so it is only reached with a leaf hashed on chain.
    function _verifyLeaf(
        bytes32 planId,
        uint16 hourIndex,
        bytes32 leaf,
        bytes32[] calldata proof
    ) private view returns (bool) {
        Attestation storage a = _attestations[planId][hourIndex];
        bytes32 root = a.evidenceRoot;
        if (root == bytes32(0)) return false;
        if (proof.length == 0 && a.nSteps != 1) return false;
        return MerkleProof.verifyCalldata(proof, root, leaf);
    }

    /// @notice Double-keccak evidence leaf hash (matches veritwin.ledger.encoding.EvidenceLeaf).
    function evidenceLeafHash(
        bytes32 planId,
        uint16 t,
        int64[6] calldata uApplied,
        int64[3] calldata y,
        int64[3] calldata dev,
        bool pass
    ) public pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(planId, t, uApplied, y, dev, pass))));
    }
}
