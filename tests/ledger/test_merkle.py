"""Merkle tree tests: known answers and an independent reference implementation.

The reference below uses pycryptodome's keccak (not eth_utils) and compares node order as
uint256 integers, the way Solidity compares ``bytes32`` in ``Hashes.commutativeKeccak256``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from Crypto.Hash import keccak as _pkeccak
from eth_abi import encode

from veritwin.ledger.merkle import (
    MerkleTree,
    from_hex,
    hash_pair,
    keccak256,
    leaf_hash,
    merkle_root,
    process_proof,
    to_hex,
    verify,
)

# ---- independent reference ------------------------------------------------------------------


def ref_keccak(data: bytes) -> bytes:
    return _pkeccak.new(digest_bits=256, data=data).digest()


def ref_leaf(encoded: bytes) -> bytes:
    """OpenZeppelin StandardMerkleTree leaf: keccak256(bytes.concat(keccak256(abi.encode(..))))."""
    return ref_keccak(ref_keccak(encoded))


def ref_node(a: bytes, b: bytes) -> bytes:
    """commutativeKeccak256 with Solidity's uint256 ordering of bytes32."""
    ia, ib = int.from_bytes(a, "big"), int.from_bytes(b, "big")
    return ref_keccak(a + b) if ia < ib else ref_keccak(b + a)


def ref_root_and_proof(leaves: list[bytes], index: int) -> tuple[bytes, list[bytes]]:
    """Recursive build: split the level into pairs, promote an odd last node, recurse."""
    if len(leaves) == 1:
        return leaves[0], []
    parents: list[bytes] = []
    sibling: bytes | None = None
    for k in range(0, len(leaves), 2):
        if k + 1 < len(leaves):
            parents.append(ref_node(leaves[k], leaves[k + 1]))
            if index == k:
                sibling = leaves[k + 1]
            elif index == k + 1:
                sibling = leaves[k]
        else:
            parents.append(leaves[k])  # promoted
    root, upper = ref_root_and_proof(parents, index // 2)
    return root, ([sibling] if sibling is not None else []) + upper


def ref_process(proof: list[bytes], leaf: bytes) -> bytes:
    """MerkleProof.processProof."""
    h = leaf
    for p in proof:
        h = ref_node(h, p)
    return h


def random_leaves(n: int, seed: int) -> list[bytes]:
    rng = np.random.default_rng(seed)
    return [
        ref_leaf(encode(["uint16", "int64[3]"], [k, [int(v) for v in rng.integers(-1e9, 1e9, 3)]]))
        for k in range(n)
    ]


# ---- known answers --------------------------------------------------------------------------


def test_keccak_known_answers() -> None:
    assert keccak256(b"").hex() == (
        "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    )
    assert keccak256(b"abc") == ref_keccak(b"abc")


def test_openzeppelin_standard_merkle_tree_readme_vector() -> None:
    """Values and root from the @openzeppelin/merkle-tree README (types address, uint256).

    With two leaves the StandardMerkleTree layout and ours coincide, so root and proof must
    match the published ones exactly.
    """
    values = [
        ("0x1111111111111111111111111111111111111111", 5000000000000000000),
        ("0x2222222222222222222222222222222222222222", 2500000000000000000),
    ]
    leaves = [leaf_hash(encode(["address", "uint256"], list(v))) for v in values]
    tree = MerkleTree(leaves)
    assert to_hex(tree.root) == (
        "0xd4dee0beab2d53f2cc83e567171bd2820e49898130a22622b10ead383e90bd77"
    )
    assert [to_hex(p) for p in tree.proof(0)] == [
        "0xb92c48e9d7abe27fd8dfd6b5dfdbfb1c9a463f80c712b66f3a5180a090cccafc"
    ]
    assert verify(tree.proof(1), tree.root, leaves[1])


def test_leaf_hash_is_double_keccak() -> None:
    data = encode(["uint256"], [42])
    assert leaf_hash(data) == ref_leaf(data) == keccak256(keccak256(data))


# ---- agreement with the reference -----------------------------------------------------------


@pytest.mark.parametrize("n", list(range(1, 41)) + [64, 96, 97])
def test_root_and_proofs_match_reference(n: int) -> None:
    leaves = random_leaves(n, seed=n)
    tree = MerkleTree(leaves)
    for i in range(n):
        ref_root, ref_proof = ref_root_and_proof(leaves, i)
        assert tree.root == ref_root
        proof = tree.proof(i)
        assert proof == ref_proof
        assert len(proof) <= math.ceil(math.log2(n)) if n > 1 else len(proof) == 0
        assert ref_process(proof, leaves[i]) == tree.root  # OZ-style fold, independent code
        assert verify(proof, tree.root, leaves[i])
        assert tree.verify(i)
    assert merkle_root(leaves) == tree.root


def test_odd_node_promotion_explicit() -> None:
    l0, l1, l2 = random_leaves(3, seed=7)
    tree = MerkleTree([l0, l1, l2])
    assert tree.root == ref_node(ref_node(l0, l1), l2)
    assert tree.proof(2) == [ref_node(l0, l1)]
    assert tree.proof(0) == [l1, l2]
    # five leaves: l4 is promoted twice
    leaves = random_leaves(5, seed=8)
    t5 = MerkleTree(leaves)
    a = ref_node(leaves[0], leaves[1])
    b = ref_node(leaves[2], leaves[3])
    assert t5.root == ref_node(ref_node(a, b), leaves[4])
    assert t5.proof(4) == [ref_node(a, b)]
    assert [len(lv) for lv in t5.levels] == [5, 3, 2, 1]


def test_single_leaf_and_empty() -> None:
    (leaf,) = random_leaves(1, seed=1)
    tree = MerkleTree([leaf])
    assert tree.root == leaf
    assert tree.proof(0) == []
    assert verify([], leaf, leaf)
    with pytest.raises(ValueError):
        MerkleTree([])
    with pytest.raises(IndexError):
        tree.proof(1)


def test_leaf_order_matters_but_pair_hash_commutes() -> None:
    leaves = random_leaves(4, seed=3)
    a, b = leaves[0], leaves[1]
    assert hash_pair(a, b) == hash_pair(b, a) == ref_node(a, b)
    swapped = [leaves[0], leaves[2], leaves[1], leaves[3]]
    assert MerkleTree(leaves).root != MerkleTree(swapped).root


def test_from_encoded_and_index_of() -> None:
    encoded = [encode(["uint16"], [k]) for k in range(6)]
    tree = MerkleTree.from_encoded(encoded)
    assert tree.leaves == tuple(ref_leaf(e) for e in encoded)
    assert tree.index_of(ref_leaf(encoded[4])) == 4
    with pytest.raises(ValueError):
        tree.index_of(b"\x00" * 32)


# ---- tamper detection -----------------------------------------------------------------------


def test_tampering_is_detected() -> None:
    leaves = random_leaves(13, seed=11)
    tree = MerkleTree(leaves)
    proof = tree.proof(5)
    assert verify(proof, tree.root, leaves[5])
    assert not verify(proof, tree.root, leaves[6])  # other leaf
    bad = list(proof)
    bad[1] = bytes([bad[1][0] ^ 1]) + bad[1][1:]
    assert not verify(bad, tree.root, leaves[5])  # altered sibling
    assert not verify(proof[:-1], tree.root, leaves[5])  # truncated proof
    assert not verify(proof, keccak256(b"other"), leaves[5])  # other root
    # an internal node is not accepted as a leaf with a shortened proof's prefix removed:
    # with double-hashed leaves, a 64-byte node pre-image never equals a leaf pre-image.
    internal = hash_pair(leaves[4], leaves[5])
    assert process_proof(proof[1:], internal) == tree.root  # it is a node of the tree ...
    assert internal not in tree.leaves  # ... but never a leaf hash


def test_malformed_inputs() -> None:
    leaves = random_leaves(2, seed=2)
    assert not verify([b"short"], leaves[0], leaves[1])
    assert not verify([], b"x", leaves[0])
    with pytest.raises(ValueError):
        MerkleTree([b"\x00" * 31])
    with pytest.raises(ValueError):
        hash_pair(b"\x00" * 32, b"\x00" * 33)


def test_hex_round_trip() -> None:
    node = keccak256(b"node")
    h = to_hex(node)
    assert h.startswith("0x") and len(h) == 66
    assert from_hex(h) == node
    assert from_hex(h[2:].upper()) == node
    assert from_hex(node) == node
    with pytest.raises(ValueError):
        from_hex("0x1234")
    with pytest.raises(ValueError):
        from_hex("zz" * 32)
