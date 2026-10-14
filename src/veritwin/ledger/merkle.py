"""Keccak-256 Merkle trees compatible with OpenZeppelin 5.x ``MerkleProof``.

Rules (docs/PHASE2_6_DESIGN.md, section L-a):

- Hash function: keccak-256 (Ethereum's, not NIST SHA3-256).
- Leaves are double-hashed like OpenZeppelin's ``StandardMerkleTree``:
  ``leaf = keccak256(keccak256(abi.encode(...)))``. :func:`leaf_hash` does this for already
  ABI-encoded bytes; everything else in this module works on 32-byte leaf hashes.
- Internal nodes use the commutative (sorted-pair) hash of ``Hashes.commutativeKeccak256``:
  ``h(a, b) = keccak256(min(a, b) || max(a, b))`` with byte-wise (big-endian uint256) ordering.
- Tree building: leaves are kept in the order given (no sorting); neighbours are paired level
  by level, and an odd last node is promoted to the next level unchanged.
- A proof is the list of sibling hashes from the leaf level upward (promoted levels contribute
  nothing). ``process_proof`` folds it exactly like ``MerkleProof.processProof``, so any proof
  built here verifies on chain with ``MerkleProof.verify(proof, root, leaf)``.

Because the pair hash is commutative, a proof carries no left/right flags; proofs of two trees
can be chained (the plan root ``R = h(S, V)`` is proved by appending ``V`` to a proof in ``S``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from eth_utils import keccak

HASH_LEN = 32
"""Length of every node, leaf hash and root, bytes."""


def keccak256(data: bytes) -> bytes:
    """Ethereum keccak-256 digest (32 bytes) of ``data``."""
    return keccak(bytes(data))


def leaf_hash(encoded: bytes) -> bytes:
    """OpenZeppelin ``StandardMerkleTree`` leaf: ``keccak256(keccak256(encoded))``.

    ``encoded`` is the ``abi.encode(...)`` byte string of the leaf's values. Double hashing keeps
    a 64-byte leaf pre-image from ever being mistaken for an internal node (second pre-image
    protection).
    """
    return keccak256(keccak256(encoded))


def _check_node(node: bytes, what: str = "node") -> bytes:
    """Return ``node`` as ``bytes`` after checking it is exactly 32 bytes long."""
    b = bytes(node)
    if len(b) != HASH_LEN:
        raise ValueError(f"{what} must be {HASH_LEN} bytes, got {len(b)}")
    return b


def hash_pair(a: bytes, b: bytes) -> bytes:
    """``Hashes.commutativeKeccak256(a, b)``: keccak256 of the sorted concatenation."""
    a = _check_node(a)
    b = _check_node(b)
    return keccak256(a + b) if a < b else keccak256(b + a)


def process_proof(proof: Iterable[bytes], leaf: bytes) -> bytes:
    """Fold ``proof`` into ``leaf`` like ``MerkleProof.processProof`` and return the root."""
    computed = _check_node(leaf, "leaf")
    for sibling in proof:
        computed = hash_pair(computed, sibling)
    return computed


def verify(proof: Iterable[bytes], root: bytes, leaf: bytes) -> bool:
    """``MerkleProof.verify``: True when ``proof`` rebuilds ``root`` from ``leaf``.

    Malformed inputs (wrong lengths) return False instead of raising, so callers that check
    untrusted packages can treat every failure the same way.
    """
    try:
        return process_proof(proof, leaf) == _check_node(root, "root")
    except (TypeError, ValueError):
        return False


class MerkleTree:
    """Merkle tree over 32-byte leaf hashes, kept in the given order.

    ``levels[0]`` are the leaves, ``levels[-1] == [root]``. Building is O(n) hashes and a proof
    has at most ``ceil(log2(n))`` siblings.
    """

    def __init__(self, leaves: Sequence[bytes]) -> None:
        if len(leaves) == 0:
            raise ValueError("a Merkle tree needs at least one leaf")
        level = [_check_node(leaf, "leaf") for leaf in leaves]
        self._levels: list[list[bytes]] = [level]
        while len(level) > 1:
            nxt = [hash_pair(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
            if len(level) % 2 == 1:
                nxt.append(level[-1])  # odd last node promoted unchanged
            self._levels.append(nxt)
            level = nxt

    @classmethod
    def from_encoded(cls, encoded_leaves: Iterable[bytes]) -> MerkleTree:
        """Build from ABI-encoded leaf values, applying :func:`leaf_hash` to each."""
        return cls([leaf_hash(e) for e in encoded_leaves])

    @property
    def root(self) -> bytes:
        """Merkle root (32 bytes). Equals the single leaf for a one-leaf tree."""
        return self._levels[-1][0]

    @property
    def leaves(self) -> tuple[bytes, ...]:
        """Leaf hashes in tree order."""
        return tuple(self._levels[0])

    @property
    def levels(self) -> tuple[tuple[bytes, ...], ...]:
        """All levels, leaves first, root last (read-only copy)."""
        return tuple(tuple(lv) for lv in self._levels)

    def __len__(self) -> int:
        return len(self._levels[0])

    def proof(self, index: int) -> list[bytes]:
        """Sibling hashes proving leaf ``index`` against :attr:`root` (leaf level first)."""
        n = len(self)
        if not 0 <= index < n:
            raise IndexError(f"leaf index {index} out of range for {n} leaves")
        out: list[bytes] = []
        i = index
        for level in self._levels[:-1]:
            sibling = i ^ 1
            if sibling < len(level):
                out.append(level[sibling])
            # else: i is the odd last node of this level and is promoted, nothing to add
            i //= 2
        return out

    def index_of(self, leaf: bytes) -> int:
        """Position of ``leaf`` (first occurrence). Raises ``ValueError`` when absent."""
        return self._levels[0].index(_check_node(leaf, "leaf"))

    def verify(self, index: int, proof: Sequence[bytes] | None = None) -> bool:
        """Check leaf ``index`` against this tree's root with ``proof`` (default: own proof)."""
        p = self.proof(index) if proof is None else proof
        return verify(p, self.root, self._levels[0][index])


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Root of the tree over ``leaves`` (32-byte leaf hashes)."""
    return MerkleTree(leaves).root


def to_hex(node: bytes) -> str:
    """``0x``-prefixed lowercase hex of a node (the form JSON packages and web3 use)."""
    return "0x" + bytes(node).hex()


def from_hex(value: str | bytes) -> bytes:
    """Parse a 32-byte node from ``0x`` hex (or pass 32 raw bytes through)."""
    if isinstance(value, bytes | bytearray | memoryview):
        return _check_node(bytes(value))
    s = value[2:] if value.startswith(("0x", "0X")) else value
    try:
        raw = bytes.fromhex(s)
    except ValueError as exc:
        raise ValueError(f"not a hex string: {value!r}") from exc
    return _check_node(raw)
