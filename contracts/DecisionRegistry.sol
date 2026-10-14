// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {AccessControl} from "@openzeppelin/contracts/access/AccessControl.sol";
import {EIP712} from "@openzeppelin/contracts/utils/cryptography/EIP712.sol";
import {ECDSA} from "@openzeppelin/contracts/utils/cryptography/ECDSA.sol";
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";

/// @title VeriTwin DecisionRegistry (module M11)
/// @notice Registry of approved control plans. A plan is identified by
///         planId = keccak256(abi.encode(string site, string date, uint16 startStep, uint32 revision))
///         and committed as a Merkle root R over its 15-minute setpoint leaves (S) and its
///         metadata leaves (V: model, twin, report and inputs digests); see docs/PHASE2_6_DESIGN.md L-a.
///         A plan is accepted only with an EIP-712 `PlanApproval` signature from an APPROVER_ROLE
///         holder, submitted by a COMMITTER_ROLE holder. The execution gate (GATE_ROLE) moves it
///         through AUTHORISED -> EXECUTING -> CLOSED; approvers or committers may REVOKE it.
/// @dev    Time arguments (validFrom, validTo, nowTs) are unix seconds supplied by the caller,
///         so simulated plant days can be replayed; the contract never compares them with
///         block.timestamp. The validity window is half-open: validFrom <= nowTs < validTo.
contract DecisionRegistry is AccessControl, EIP712 {
    bytes32 public constant APPROVER_ROLE = keccak256("APPROVER_ROLE");
    bytes32 public constant COMMITTER_ROLE = keccak256("COMMITTER_ROLE");
    bytes32 public constant GATE_ROLE = keccak256("GATE_ROLE");

    /// @notice Meta leaf tags (docs/PHASE2_6_DESIGN.md L-a).
    bytes32 public constant TAG_MODEL = keccak256("MODEL");
    bytes32 public constant TAG_TWIN = keccak256("TWIN");
    bytes32 public constant TAG_REPORT = keccak256("REPORT");
    bytes32 public constant TAG_INPUTS = keccak256("INPUTS");

    /// @notice EIP-712 struct type hashed by the approver's wallet.
    bytes32 public constant PLAN_APPROVAL_TYPEHASH = keccak256(
        "PlanApproval(bytes32 planId,bytes32 root,uint64 validFrom,uint64 validTo,"
        "bytes32 twinVersion,bytes32 modelHash,bytes32 reportHash)"
    );

    enum Status {
        NONE,
        AUTHORISED,
        EXECUTING,
        CLOSED,
        REVOKED
    }

    struct Plan {
        bytes32 root;          // plan root R = commutativeKeccak256(S, V)
        bytes32 twinVersion;   // sha256 of the twin parameters + code version
        bytes32 modelHash;     // sha256 of the generator checkpoint
        bytes32 reportHash;    // sha256 of the canonical constraint report JSON
        uint64 validFrom;      // unix s, inclusive
        uint64 validTo;        // unix s, exclusive
        uint64 committedAt;    // block.timestamp of the commit
        uint64 statusChangedAt; // block.timestamp of the last status change
        address approver;      // recovered EIP-712 signer
        address committer;     // msg.sender of commit
        Status status;
    }

    mapping(bytes32 planId => Plan) private _plans;
    bytes32[] private _planIds;

    event PlanCommitted(
        bytes32 indexed planId,
        bytes32 root,
        address indexed approver,
        address indexed committer,
        uint64 validFrom,
        uint64 validTo,
        bytes32 twinVersion,
        bytes32 modelHash,
        bytes32 reportHash
    );
    event PlanStatusChanged(bytes32 indexed planId, Status from, Status to, address indexed actor);
    event PlanRevoked(bytes32 indexed planId, bytes32 reason, address indexed actor);

    error PlanAlreadyExists(bytes32 planId);
    error UnknownPlan(bytes32 planId);
    error InvalidRoot();
    error InvalidWindow(uint64 validFrom, uint64 validTo);
    error NotApprover(address signer);
    error InvalidStatus(bytes32 planId, Status current);
    error Unauthorized(address account);

    /// @param admin account that receives DEFAULT_ADMIN_ROLE (it grants the other roles).
    constructor(address admin) EIP712("VeriTwin", "1") {
        _grantRole(DEFAULT_ADMIN_ROLE, admin);
    }

    // ------------------------------------------------------------------ commits

    /// @notice Commit an approved plan. Caller needs COMMITTER_ROLE; the EIP-712 signer of
    ///         `approverSig` needs APPROVER_ROLE.
    function commit(
        bytes32 planId,
        bytes32 root,
        uint64 validFrom,
        uint64 validTo,
        bytes32 twinVersion,
        bytes32 modelHash,
        bytes32 reportHash,
        bytes calldata approverSig
    ) external onlyRole(COMMITTER_ROLE) returns (address approver) {
        if (_plans[planId].status != Status.NONE) revert PlanAlreadyExists(planId);
        if (root == bytes32(0)) revert InvalidRoot();
        if (validTo <= validFrom) revert InvalidWindow(validFrom, validTo);

        approver = recoverApprover(
            planId, root, validFrom, validTo, twinVersion, modelHash, reportHash, approverSig
        );
        if (!hasRole(APPROVER_ROLE, approver)) revert NotApprover(approver);

        uint64 nowBlock = uint64(block.timestamp);
        _plans[planId] = Plan({
            root: root,
            twinVersion: twinVersion,
            modelHash: modelHash,
            reportHash: reportHash,
            validFrom: validFrom,
            validTo: validTo,
            committedAt: nowBlock,
            statusChangedAt: nowBlock,
            approver: approver,
            committer: msg.sender,
            status: Status.AUTHORISED
        });
        _planIds.push(planId);

        emit PlanCommitted(
            planId, root, approver, msg.sender, validFrom, validTo, twinVersion, modelHash, reportHash
        );
        emit PlanStatusChanged(planId, Status.NONE, Status.AUTHORISED, msg.sender);
    }

    /// @notice EIP-712 digest the approver signs (exposed so off-chain signers can cross-check).
    function approvalDigest(
        bytes32 planId,
        bytes32 root,
        uint64 validFrom,
        uint64 validTo,
        bytes32 twinVersion,
        bytes32 modelHash,
        bytes32 reportHash
    ) public view returns (bytes32) {
        bytes32 structHash = keccak256(
            abi.encode(
                PLAN_APPROVAL_TYPEHASH,
                planId,
                root,
                validFrom,
                validTo,
                twinVersion,
                modelHash,
                reportHash
            )
        );
        return _hashTypedDataV4(structHash);
    }

    /// @notice Recover the signer of a PlanApproval signature (65-byte r||s||v). Reverts on a
    ///         malformed or malleable (high-s) signature.
    function recoverApprover(
        bytes32 planId,
        bytes32 root,
        uint64 validFrom,
        uint64 validTo,
        bytes32 twinVersion,
        bytes32 modelHash,
        bytes32 reportHash,
        bytes calldata approverSig
    ) public view returns (address) {
        bytes32 digest =
            approvalDigest(planId, root, validFrom, validTo, twinVersion, modelHash, reportHash);
        return ECDSA.recoverCalldata(digest, approverSig);
    }

    // ------------------------------------------------------------------ status changes

    /// @notice The execution gate starts executing a plan (AUTHORISED -> EXECUTING).
    function markExecuting(bytes32 planId) external onlyRole(GATE_ROLE) {
        Plan storage p = _existing(planId);
        if (p.status != Status.AUTHORISED) revert InvalidStatus(planId, p.status);
        _setStatus(planId, p, Status.EXECUTING);
    }

    /// @notice Close a plan that finished or was superseded by a newer revision
    ///         (AUTHORISED or EXECUTING -> CLOSED). Caller needs GATE_ROLE or COMMITTER_ROLE.
    function close(bytes32 planId) external {
        if (!hasRole(GATE_ROLE, msg.sender) && !hasRole(COMMITTER_ROLE, msg.sender)) {
            revert Unauthorized(msg.sender);
        }
        Plan storage p = _existing(planId);
        if (p.status != Status.AUTHORISED && p.status != Status.EXECUTING) {
            revert InvalidStatus(planId, p.status);
        }
        _setStatus(planId, p, Status.CLOSED);
    }

    /// @notice Withdraw authorisation (AUTHORISED or EXECUTING -> REVOKED). Caller needs
    ///         APPROVER_ROLE, COMMITTER_ROLE or DEFAULT_ADMIN_ROLE. Revoking only ever makes the
    ///         gate fall back to the safe schedule, so the wider role set fails safe.
    /// @param reason free-form 32-byte reason code (e.g. keccak256("drift")).
    function revoke(bytes32 planId, bytes32 reason) external {
        if (
            !hasRole(APPROVER_ROLE, msg.sender) && !hasRole(COMMITTER_ROLE, msg.sender)
                && !hasRole(DEFAULT_ADMIN_ROLE, msg.sender)
        ) {
            revert Unauthorized(msg.sender);
        }
        Plan storage p = _existing(planId);
        if (p.status != Status.AUTHORISED && p.status != Status.EXECUTING) {
            revert InvalidStatus(planId, p.status);
        }
        _setStatus(planId, p, Status.REVOKED);
        emit PlanRevoked(planId, reason, msg.sender);
    }

    // ------------------------------------------------------------------ views

    function getPlan(bytes32 planId) external view returns (Plan memory) {
        return _plans[planId];
    }

    function planStatus(bytes32 planId) external view returns (Status) {
        return _plans[planId].status;
    }

    function planExists(bytes32 planId) public view returns (bool) {
        return _plans[planId].status != Status.NONE;
    }

    function planCount() external view returns (uint256) {
        return _planIds.length;
    }

    function planIdAt(uint256 index) external view returns (bytes32) {
        return _planIds[index];
    }

    /// @notice True when the plan is AUTHORISED or EXECUTING and validFrom <= nowTs < validTo.
    /// @param nowTs caller's clock, unix seconds (simulated plant time in experiments).
    function isExecutable(bytes32 planId, uint64 nowTs) external view returns (bool) {
        Plan storage p = _plans[planId];
        bool live = p.status == Status.AUTHORISED || p.status == Status.EXECUTING;
        return live && p.validFrom <= nowTs && nowTs < p.validTo;
    }

    /// @notice Value-level step check (the design's `verifyStep(planId, leaf, proof)`, with
    ///         the leaf passed as its VALUES): the leaf keccak256(keccak256(abi.encode(t, u,
    ///         xhat, band))) is computed on chain, so the root, an internal node of S, S itself
    ///         or a meta leaf can never pass as a step (second-preimage safe). There is
    ///         deliberately no public entry point that accepts a caller-supplied leaf hash.
    /// @param t     absolute 15-minute step index of the day.
    /// @param u     committed setpoints x 1000 (physical units of the spec's U columns).
    /// @param xhat  predicted state x 1000.
    /// @param band  admissible deviation band x 1000 for (p_grid_kw, tes_soc, bat_soc).
    /// @param proof proof in S followed by V (never empty, since R = h(S, V)).
    function verifyStep(
        bytes32 planId,
        uint16 t,
        int64[6] calldata u,
        int64[7] calldata xhat,
        int64[3] calldata band,
        bytes32[] calldata proof
    ) external view returns (bool) {
        return _verifyLeaf(planId, stepLeafHash(t, u, xhat, band), proof);
    }

    /// @notice Value-level meta check for one of the four meta leaves (tag MODEL, TWIN,
    ///         REPORT or INPUTS; any other tag is false). `value` is the sha256 digest.
    /// @param proof proof in V followed by S.
    function verifyMeta(bytes32 planId, bytes32 tag, bytes32 value, bytes32[] calldata proof)
        external
        view
        returns (bool)
    {
        if (
            tag != TAG_MODEL && tag != TAG_TWIN && tag != TAG_REPORT && tag != TAG_INPUTS
        ) return false;
        return _verifyLeaf(planId, metaLeafHash(tag, value), proof);
    }

    /// @notice Double-keccak step leaf hash (matches veritwin.ledger.encoding.StepLeaf.hash).
    function stepLeafHash(
        uint16 t,
        int64[6] calldata u,
        int64[7] calldata xhat,
        int64[3] calldata band
    ) public pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(t, u, xhat, band))));
    }

    /// @notice Double-keccak meta leaf hash (matches veritwin.ledger.encoding.MetaLeaf.hash).
    function metaLeafHash(bytes32 tag, bytes32 value) public pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(tag, value))));
    }

    // ------------------------------------------------------------------ internals

    /// @dev Leaf-HASH level fold of `leaf` into the committed root R (OpenZeppelin sorted-pair
    ///      hashing). Internal only: it cannot tell a leaf hash from an internal node, so
    ///      callers must pass a leaf hashed on chain from its values. False for an unknown
    ///      plan or an empty proof (every genuine leaf has at least one sibling).
    function _verifyLeaf(bytes32 planId, bytes32 leaf, bytes32[] calldata proof)
        private
        view
        returns (bool)
    {
        Plan storage p = _plans[planId];
        if (p.status == Status.NONE || proof.length == 0) return false;
        return MerkleProof.verifyCalldata(proof, p.root, leaf);
    }

    function _existing(bytes32 planId) private view returns (Plan storage p) {
        p = _plans[planId];
        if (p.status == Status.NONE) revert UnknownPlan(planId);
    }

    function _setStatus(bytes32 planId, Plan storage p, Status to) private {
        Status from = p.status;
        p.status = to;
        p.statusChangedAt = uint64(block.timestamp);
        emit PlanStatusChanged(planId, from, to, msg.sender);
    }
}
