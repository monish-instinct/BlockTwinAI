"""Commitment encoding tests: fixed point, hand-built ABI known answers, plan trees, evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from Crypto.Hash import keccak as _pkeccak

from veritwin.ledger.artifacts import ArtifactStore, canonical_json, json_sha256
from veritwin.ledger.encoding import (
    BAND_VARS,
    FIXED_POINT,
    HORIZON_STEPS,
    META_KEYS,
    META_TAGS,
    REPORT_GRID_KEY,
    EvidenceLeaf,
    MetaLeaf,
    MetaValues,
    ObservableReference,
    PlanCommitment,
    StepLeaf,
    build_plan_commitment,
    committed_report,
    evidence_root,
    evidence_tree,
    from_fixed,
    normalise_date,
    plan_id,
    sha256_bytes32,
    steps_of_hour,
    to_fixed,
    to_fixed_array,
    with_grid_prediction,
)
from veritwin.schema import ACTIONS, D_U, D_X, STATES, X
from veritwin.spec import load_spec

# ---- independent reference: hand-rolled ABI words + pycryptodome keccak -----------------------


def kec(data: bytes) -> bytes:
    return _pkeccak.new(digest_bits=256, data=data).digest()


def w_uint(v: int) -> bytes:
    assert v >= 0
    return v.to_bytes(32, "big")


def w_int(v: int) -> bytes:
    return (v % (1 << 256)).to_bytes(32, "big")  # two's complement, sign-extended


def w_str_tail(s: str) -> bytes:
    raw = s.encode("utf-8")
    pad = (-len(raw)) % 32
    return w_uint(len(raw)) + raw + b"\x00" * pad


def ref_node(a: bytes, b: bytes) -> bytes:
    return kec(a + b) if int.from_bytes(a, "big") < int.from_bytes(b, "big") else kec(b + a)


def ref_root(nodes: list[bytes]) -> bytes:
    while len(nodes) > 1:
        nxt = [ref_node(nodes[i], nodes[i + 1]) for i in range(0, len(nodes) - 1, 2)]
        if len(nodes) % 2:
            nxt.append(nodes[-1])
        nodes = nxt
    return nodes[0]


def ref_fold(proof: list[bytes], leaf: bytes) -> bytes:
    h = leaf
    for p in proof:
        h = ref_node(h, p)
    return h


META = MetaValues(
    model_hash="0x" + "a1" * 32,
    twin_version="b2" * 32,
    report_hash=bytes.fromhex("c3" * 32),
    inputs_hash="0X" + "D4" * 32,
)


def make_plan(T: int = 96, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = np.column_stack(
        [
            rng.uniform(0, 700, T),  # q_ch_kw
            rng.uniform(5.5, 9.0, T),  # t_chws_c
            rng.uniform(-250, 250, T),  # p_bat_kw
            rng.uniform(0, 1, (T, 3)),  # run fractions
        ]
    )
    states = np.column_stack(
        [
            rng.uniform(0.2, 0.95, T + 1),
            rng.uniform(0.1, 0.9, T + 1),
            np.cumsum(rng.uniform(0, 15, (T + 1, 3)), axis=0),
            rng.uniform(0, 700, T + 1),
            rng.uniform(0, 665, T + 1),
        ]
    )
    band = np.column_stack(
        [rng.uniform(10, 50, T), rng.uniform(0.02, 0.1, T), rng.uniform(0.02, 0.1, T)]
    )
    assert u.shape == (T, D_U) and states.shape == (T + 1, D_X)
    return u, states, band


# ---- fixed point ------------------------------------------------------------------------------


def test_fixed_point_rules() -> None:
    assert FIXED_POINT == 1000
    assert to_fixed(6.7) == 6700
    assert to_fixed(-249.9996) == -250000
    assert to_fixed(0.0015) == 2  # 1.5 -> 2 (round half to even, exact binary product)
    assert to_fixed(0.0025) == 2  # 2.5 -> 2
    assert to_fixed(-0.0004) == 0
    assert to_fixed(np.float32(0.5)) == 500
    assert to_fixed_array([1.0, 2.0004, -3], 3) == (1000, 2000, -3000)
    assert to_fixed(2.0005) == 2001  # binary 2000.5000000000002 rounds up
    assert from_fixed(6700) == pytest.approx(6.7)
    np.testing.assert_allclose(from_fixed([1000, -2500]), [1.0, -2.5])
    for bad in (float("nan"), float("inf"), -float("inf"), 1e17):
        with pytest.raises(ValueError):
            to_fixed(bad)
    with pytest.raises(ValueError):
        to_fixed_array([1.0, 2.0], 3)


def test_fixed_point_matches_config_defaults() -> None:
    cd = pytest.importorskip("veritwin.config_defaults")
    assert cd.FIXED_POINT == FIXED_POINT


def test_band_vars_and_layout() -> None:
    assert BAND_VARS == ("p_grid_kw", "tes_soc", "bat_soc")
    assert len(ACTIONS) == 6 and len(STATES) == 7  # int64[6] / int64[7] in the leaf ABI


# ---- leaf encodings against hand-built ABI ----------------------------------------------------


def test_step_leaf_matches_hand_built_abi() -> None:
    u = (350000, 6700, -125000, 1000, 0, 500)
    xhat = (500, 650, 15000, 3000, 0, 340000, 412500)
    band = (25000, 50, 40)
    leaf = StepLeaf(t=37, u=u, xhat=xhat, band=band)
    expected = w_uint(37) + b"".join(w_int(v) for v in (*u, *xhat, *band))
    assert len(expected) == 17 * 32
    assert leaf.encode() == expected
    assert leaf.hash() == kec(kec(expected))
    # from physical floats gives the same leaf
    phys = StepLeaf.from_physical(
        37,
        [350.0, 6.7, -125.0, 1.0, 0.0, 0.5],
        [0.5, 0.65, 15.0, 3.0, 0.0, 340.0, 412.5],
        [25.0, 0.05, 0.04],
    )
    assert phys == leaf
    np.testing.assert_allclose(phys.u_physical, [350.0, 6.7, -125.0, 1.0, 0.0, 0.5])
    np.testing.assert_allclose(phys.band_physical, [25.0, 0.05, 0.04])


def test_step_leaf_validation() -> None:
    ok = {"t": 0, "u": (0,) * 6, "xhat": (0,) * 7, "band": (0,) * 3}
    StepLeaf(**ok)
    with pytest.raises(ValueError):
        StepLeaf(**{**ok, "t": 70000})
    with pytest.raises(ValueError):
        StepLeaf(**{**ok, "u": (0,) * 5})
    with pytest.raises(ValueError):
        StepLeaf(**{**ok, "band": (0, -1, 0)})
    with pytest.raises(TypeError):
        StepLeaf(**{**ok, "u": (0.5,) + (0,) * 5})
    with pytest.raises(ValueError):
        StepLeaf(**{**ok, "xhat": (2**63,) + (0,) * 6})
    with pytest.raises(ValueError):
        StepLeaf.from_physical(0, [0] * 6, [0] * 7, [1.0, -0.1, 0.0])


def test_meta_leaf_matches_hand_built_abi() -> None:
    for key in META_KEYS:
        assert META_TAGS[key] == kec(key.encode())
    value = bytes(range(32))
    leaf = MetaLeaf("REPORT", value)
    assert leaf.encode() == kec(b"REPORT") + value
    assert leaf.hash() == kec(kec(kec(b"REPORT") + value))
    assert MetaLeaf.from_dict(leaf.to_dict()) == leaf
    assert MetaLeaf.from_dict({"tag": leaf.to_dict()["tag"], "value": value.hex()}) == leaf
    with pytest.raises(ValueError):
        MetaLeaf("OTHER", value)
    with pytest.raises(ValueError):
        MetaLeaf.from_dict({"key": "MODEL", "tag": "0x" + kec(b"TWIN").hex(), "value": value})


def test_plan_id_matches_hand_built_abi() -> None:
    site, date = "VeriTwin reference factory", "2026-10-12"
    head = w_uint(4 * 32) + w_uint(4 * 32 + len(w_str_tail(site))) + w_uint(32) + w_uint(3)
    expected = kec(head + w_str_tail(site) + w_str_tail(date))
    assert plan_id(site, date, 32, 3) == expected
    # date forms normalise to the same YYYY-MM-DD string
    ts = pd.Timestamp("2026-10-12 00:00", tz="Asia/Kolkata")
    assert normalise_date(ts) == "2026-10-12"
    assert plan_id(site, ts, 32, 3) == expected
    assert plan_id(site, ts.date(), 32, 3) == expected
    # every field matters
    assert plan_id(site, date, 32, 4) != expected
    assert plan_id(site, date, 33, 3) != expected
    assert plan_id(site, "2026-10-13", 32, 3) != expected
    assert plan_id(site + "x", date, 32, 3) != expected
    with pytest.raises(ValueError):
        plan_id(site, date, 32, 2**32)
    with pytest.raises(ValueError):
        plan_id("", date, 0, 0)


def test_evidence_leaf_matches_hand_built_abi() -> None:
    pid = kec(b"plan")
    ev = EvidenceLeaf.build(
        pid,
        t=41,
        u_applied=[300.0, 7.0, -50.0, 1.0, 1.0, 0.0],
        y=[412.3, 0.512, 0.497],
        yhat=[400.0, 0.5, 0.5],
        band=(15000, 20, 5),
    )
    assert ev.y == (412300, 512, 497)
    assert ev.dev == (12300, 12, 3)
    assert ev.passed
    expected = (
        pid
        + w_uint(41)
        + b"".join(w_int(v) for v in (300000, 7000, -50000, 1000, 1000, 0))
        + b"".join(w_int(v) for v in (412300, 512, 497))
        + b"".join(w_int(v) for v in (12300, 12, 3))
        + w_uint(1)
    )
    assert ev.encode() == expected
    assert ev.hash() == kec(kec(expected))
    assert ev.hour == 10
    assert EvidenceLeaf.from_dict(json.loads(json.dumps(ev.to_dict()))) == ev


def test_evidence_band_edges() -> None:
    pid = kec(b"p")
    band = (1000, 10, 10)
    u = [0.0] * 6
    at_edge = EvidenceLeaf.build(pid, 0, u, [101.0, 0.51, 0.49], [100.0, 0.5, 0.5], band)
    assert at_edge.dev == band and at_edge.passed  # dev == band passes
    over = EvidenceLeaf.build(pid, 0, u, [101.001, 0.51, 0.49], [100.0, 0.5, 0.5], band)
    assert not over.passed
    assert over.encode()[-1] == 0  # bool false


def _bound_plan(
    p_grid_hat: np.ndarray, *, start: int = 0, report_extra: dict | None = None
) -> tuple[PlanCommitment, dict, np.ndarray]:
    """Constant plan (q_ch 300 kW, SOCs 0.6/0.4) whose REPORT digest commits ``p_grid_hat``."""
    u = np.zeros((96, D_U))
    u[:, 0] = 300.0
    states = np.zeros((97, D_X))
    states[:, X["tes_soc"]] = 0.6
    states[:, X["bat_soc"]] = 0.4
    report = with_grid_prediction({"feasible": True, **(report_extra or {})}, p_grid_hat)
    meta = MetaValues(
        META.model_hash, META.twin_version, bytes.fromhex(json_sha256(report)), META.inputs_hash
    )
    c = build_plan_commitment(u, states, [20.0, 0.05, 0.05], start_step=start, meta=meta)
    return c, report, u


def test_evidence_from_step_leaf_uses_committed_references() -> None:
    c, report, u = _bound_plan(np.full(96, 200.0), start=4)
    ref = ObservableReference(c, report)
    leaf = c.step_leaf(8)
    np.testing.assert_allclose(ref.yhat(8), [200.0, 0.6, 0.4])
    np.testing.assert_allclose(ref.band(8), [20.0, 0.05, 0.05])
    ev = EvidenceLeaf.from_step_leaf(kec(b"x"), leaf, u[8], [210.0, 0.62, 0.38], ref)
    assert ev.t == 8
    assert ev.dev == (10000, 20, 20) and ev.passed
    assert ev == ref.evidence(kec(b"x"), 8, u[8], [210.0, 0.62, 0.38])
    ev2 = EvidenceLeaf.from_step_leaf(kec(b"x"), leaf, u[8], [210.0, 0.70, 0.38], ref)
    assert not ev2.passed
    # a caller-chosen grid reference is refused (finding: not bound to R)
    with pytest.raises(TypeError):
        EvidenceLeaf.from_step_leaf(kec(b"x"), leaf, u[8], [210.0, 0.62, 0.38], 200.0)  # type: ignore[arg-type]
    # a leaf that is not the committed one is refused
    forged = StepLeaf(t=8, u=leaf.u, xhat=leaf.xhat, band=(10**9, 10**6, 10**6))
    with pytest.raises(ValueError):
        EvidenceLeaf.from_step_leaf(kec(b"x"), forged, u[8], [210.0, 0.62, 0.38], ref)
    with pytest.raises(KeyError):
        ref.evidence(kec(b"x"), 3, u[3], [200.0, 0.6, 0.4])  # before start_step: not committed


def test_grid_reference_is_bound_to_the_plan_root() -> None:
    """Reviewer probe: q_ch 300 kW plan, band 20 kW, measured grid 900 kW. With the old API the
    same leaf gave pass=False (reference 300 kW) or pass=True (reference 900 kW), both valid
    for R. Now the reference comes from the committed report, so only one answer exists."""
    c, report, u = _bound_plan(np.full(96, 300.0))
    pid = kec(b"plan")
    ref = ObservableReference(c, report)
    ev = ref.evidence(pid, 10, u[10], [900.0, 0.6, 0.4])
    assert ev.dev == (600000, 0, 0) and not ev.passed
    assert ref.check(ev) and ref.check(ev, plan_id=pid)
    # a monitor that swaps in its own reference produces a leaf the auditor rejects
    lenient = EvidenceLeaf.build(
        pid, 10, u[10], [900.0, 0.6, 0.4], [900.0, 0.6, 0.4], (20000, 50, 50)
    )
    assert lenient.passed and not ref.check(lenient)
    flipped = EvidenceLeaf(pid, 10, ev.u_applied, ev.y, ev.dev, True)
    assert not ref.check(flipped)
    assert not ref.check(EvidenceLeaf(pid, 10, ev.u_applied, ev.y, (0, 0, 0), False))
    assert not ref.check(ev, plan_id=kec(b"other plan"))
    # a report with a different grid prediction is not the committed one
    report_900 = with_grid_prediction(report, np.full(96, 900.0))
    with pytest.raises(ValueError, match="REPORT digest"):
        ObservableReference(c, report_900)
    # changing the prediction changes the REPORT digest, hence the plan root
    c_900, _, _ = _bound_plan(np.full(96, 900.0))
    assert c_900.root != c.root and c_900.step_root == c.step_root


def test_observable_reference_from_bytes_and_store(tmp_path: Path) -> None:
    grid = np.linspace(150.0, 450.0, 96) + 1e-7  # canonical JSON keeps 6 dp
    c, report, _ = _bound_plan(grid, start=40, report_extra={"max_margin": -0.25})
    store = ArtifactStore(tmp_path / "artifacts")
    digest = store.put_json(report)
    assert bytes.fromhex(digest) == c.meta.report_hash
    by_store = ObservableReference.from_store(c, store)
    by_bytes = ObservableReference(c, canonical_json(report))
    by_map = ObservableReference(c, report)
    assert by_store.p_grid_hat == by_bytes.p_grid_hat == by_map.p_grid_hat
    assert len(by_map.p_grid_hat) == 56
    assert by_map.yhat_fixed(41)[0] == to_fixed(round(grid[41], 6))
    with pytest.raises(ValueError):
        ObservableReference(c, canonical_json(report) + b" ")  # not the committed bytes
    with pytest.raises(KeyError):
        ObservableReference.from_store(c, ArtifactStore(tmp_path / "empty"))


@pytest.mark.parametrize(
    "bad",
    [
        {"feasible": True},  # no grid prediction
        {"p_grid_hat_kw": [300.0] * 95},  # not full day
        {"p_grid_hat_kw": {"0": 300.0}},
        {"p_grid_hat_kw": [300.0] * 50 + [None] + [300.0] * 45},  # committed step not a number
        {"p_grid_hat_kw": [300.0] * 50 + [True] + [300.0] * 45},
    ],
)
def test_observable_reference_rejects_malformed_reports(bad: dict) -> None:
    c, _, _ = _bound_plan(np.full(96, 300.0), start=8)
    meta = MetaValues(
        META.model_hash, META.twin_version, bytes.fromhex(json_sha256(bad)), META.inputs_hash
    )
    c_bad = PlanCommitment(8, c.step_leaves, meta.leaves())
    with pytest.raises(ValueError):
        ObservableReference(c_bad, bad)


def test_observable_reference_report_edge_cases() -> None:
    c, report, _ = _bound_plan(np.full(96, 300.0), start=8)
    # executed-prefix entries are ignored (e.g. None) as long as the committed ones are numbers
    loose = {"p_grid_hat_kw": [None] * 8 + [300] * 88}
    meta = MetaValues(
        META.model_hash, META.twin_version, bytes.fromhex(json_sha256(loose)), META.inputs_hash
    )
    ref = ObservableReference(PlanCommitment(8, c.step_leaves, meta.leaves()), loose)
    assert ref.p_grid_hat == (300000,) * 88
    # non-finite JSON constants and non-object JSON are rejected even if the digest matches
    for raw in (b'{"p_grid_hat_kw":[NaN]}', b"[1,2,3]"):
        meta = MetaValues(META.model_hash, META.twin_version, sha256_bytes32(raw), META.inputs_hash)
        with pytest.raises(ValueError):
            ObservableReference(PlanCommitment(8, c.step_leaves, meta.leaves()), raw)
    with pytest.raises(TypeError):
        ObservableReference(c, 42)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ObservableReference(c.to_dict(), report)  # type: ignore[arg-type]
    assert committed_report(report, c.meta.report_hash) == json.loads(canonical_json(report))


def test_with_grid_prediction_validation() -> None:
    base = {"feasible": True, "p_grid_hat_kw": "stale"}
    out = with_grid_prediction(base, np.arange(96.0))
    assert out["p_grid_hat_kw"] == [float(v) for v in range(96)] and out is not base
    assert base["p_grid_hat_kw"] == "stale"  # input not mutated
    assert len(with_grid_prediction({}, np.zeros(48), horizon=48)["p_grid_hat_kw"]) == 48
    with pytest.raises(ValueError):
        with_grid_prediction({}, np.zeros(64))  # suffix-shaped: must be full day
    with pytest.raises(ValueError):
        with_grid_prediction({}, np.r_[np.zeros(95), np.nan])
    with pytest.raises(TypeError):
        with_grid_prediction([1, 2], np.zeros(96))  # type: ignore[arg-type]


def test_evidence_root_hourly() -> None:
    pid = kec(b"plan")
    leaves = [
        EvidenceLeaf.build(pid, t, [float(t)] * 6, [1.0, 0.5, 0.5], [1.0, 0.5, 0.5], (0, 0, 0))
        for t in steps_of_hour(5)
    ]
    assert [e.t for e in leaves] == [20, 21, 22, 23]
    root = evidence_root(leaves)
    assert root == ref_root([kec(kec(e.encode())) for e in leaves])
    assert evidence_root(list(reversed(leaves))) == root  # ordered by step
    with pytest.raises(ValueError):
        evidence_root([leaves[0], leaves[0]])


# ---- plan commitment --------------------------------------------------------------------------


@pytest.mark.parametrize("start", [0, 1, 37, 94, 95])
def test_plan_commitment_against_reference(start: int) -> None:
    u, states, band = make_plan(seed=start)
    c = build_plan_commitment(u, states, band, start_step=start, meta=META)
    T = u.shape[0]
    assert c.start_step == start and c.end_step == T and len(c.step_leaves) == T - start

    step_hashes = []
    for t in range(start, T):
        leaf = c.step_leaf(t)
        assert leaf.t == t
        assert leaf.u == tuple(round(v * 1000) for v in u[t])
        assert leaf.xhat == tuple(round(v * 1000) for v in states[t + 1])  # state AFTER step t
        step_hashes.append(kec(kec(leaf.encode())))
    meta_hashes = [
        kec(kec(kec(k.encode()) + v))
        for k, v in zip(
            META_KEYS,
            [META.model_hash, META.twin_version, META.report_hash, META.inputs_hash],
            strict=True,
        )
    ]
    S, V = ref_root(step_hashes), ref_root(meta_hashes)
    assert c.step_root == S and c.meta_root == V
    assert c.root == ref_node(S, V) == ref_node(V, S)

    for t in range(start, T):
        proof = c.step_proof(t)
        assert proof[-1] == V
        assert ref_fold(proof, step_hashes[t - start]) == c.root
        assert c.verify_step(t)
    for k, key in enumerate(META_KEYS):
        proof = c.meta_proof(key)
        assert proof[-1] == S and len(proof) == 3  # two levels in V, then S
        assert ref_fold(proof, meta_hashes[k]) == c.root
        assert c.verify_meta(key)
    if start == 95:
        assert c.step_proof(95) == [V]  # single step leaf: S is the leaf itself


def test_xhat_layouts_and_band_broadcast_agree() -> None:
    u, states, band = make_plan(seed=3)
    c1 = build_plan_commitment(u, states, band[0], start_step=10, meta=META)
    c2 = build_plan_commitment(
        u, states[1:], np.tile(band[0], (96, 1)), start_step=10, meta=META.to_dict()
    )
    assert c1.root == c2.root
    with pytest.raises(ValueError):
        build_plan_commitment(u, states[2:], band, start_step=0, meta=META)
    with pytest.raises(ValueError):
        build_plan_commitment(u, states, band, start_step=96, meta=META)
    with pytest.raises(ValueError):
        build_plan_commitment(u[:, :5], states, band, start_step=0, meta=META)


def test_horizon_matches_spec() -> None:
    assert HORIZON_STEPS == load_spec().time.horizon_steps == 96
    assert REPORT_GRID_KEY == "p_grid_hat_kw"


def test_suffix_shaped_input_is_rejected_in_full_layout() -> None:
    """Reviewer probe: a Controller-style suffix u [64, 6] with start_step=32 used to commit
    steps 32..63 with the setpoints of steps 64..95 and drop 64..95."""
    full = np.arange(96 * 6, dtype=np.float64).reshape(96, 6)
    with pytest.raises(ValueError, match="layout='suffix'"):
        build_plan_commitment(
            full[32:], np.zeros((65, D_X)), [1.0, 0.01, 0.01], start_step=32, meta=META
        )
    with pytest.raises(ValueError, match="needs 96"):
        build_plan_commitment(
            full[:90], np.zeros((91, D_X)), [1.0, 0.01, 0.01], start_step=0, meta=META
        )
    # declared suffix layout is offset correctly: step 32 gets the true row 32
    c = build_plan_commitment(
        full[32:],
        np.zeros((65, D_X)),
        [1.0, 0.01, 0.01],
        start_step=32,
        meta=META,
        layout="suffix",
    )
    assert (c.start_step, c.end_step) == (32, 96)
    np.testing.assert_allclose(c.setpoint(32), full[32])
    np.testing.assert_allclose(c.setpoint(95), full[95])


@pytest.mark.parametrize("start", [0, 1, 32, 95])
def test_suffix_layout_commits_the_same_plan_as_full(start: int) -> None:
    u, states, band = make_plan(seed=40 + start)
    ref = build_plan_commitment(u, states, band, start_step=start, meta=META)
    ref_const = build_plan_commitment(u, states, band[0], start_step=start, meta=META)
    for xs in (states[start:], states[start + 1 :]):  # [H-s+1] states layout and [H-s]
        c = build_plan_commitment(
            u[start:], xs, band[start:], start_step=start, meta=META, layout="suffix"
        )
        assert c.root == ref.root
        c_const = build_plan_commitment(
            u[start:], xs, band[0], start_step=start, meta=META, layout="suffix"
        )
        assert c_const.root == ref_const.root
    if start > 1:  # full-day arrays declared as suffix are rejected (row count mismatch)
        with pytest.raises(ValueError, match="layout='full'"):
            build_plan_commitment(u, states, band, start_step=start, meta=META, layout="suffix")
        with pytest.raises(ValueError):  # suffix u with full-day states
            build_plan_commitment(
                u[start:], states, band[start:], start_step=start, meta=META, layout="suffix"
            )
        with pytest.raises(ValueError):  # suffix u with full-day band
            build_plan_commitment(
                u[start:], states[start:], band, start_step=start, meta=META, layout="suffix"
            )


def test_horizon_argument() -> None:
    u, states, band = make_plan(T=48, seed=7)
    c = build_plan_commitment(u, states, band, start_step=10, meta=META, horizon=48)
    assert c.end_step == 48
    with pytest.raises(ValueError):  # 48-row plan against the default 96-step horizon
        build_plan_commitment(u, states, band, start_step=10, meta=META)
    with pytest.raises(ValueError):
        build_plan_commitment(u, states, band, start_step=48, meta=META, horizon=48)
    with pytest.raises(ValueError):
        build_plan_commitment(u, states, band, start_step=0, meta=META, horizon=0)
    with pytest.raises(TypeError):
        build_plan_commitment(u, states, band, start_step=0, meta=META, horizon=48.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_plan_commitment(u, states, band, start_step=0, meta=META, horizon=48, layout="prefix")  # type: ignore[arg-type]
    # from_dict can insist that a package runs to the end of the day
    d = c.to_dict()
    assert PlanCommitment.from_dict(d, horizon=48) == c
    with pytest.raises(ValueError):
        PlanCommitment.from_dict(d, horizon=96)
    d["step_leaves"] = d["step_leaves"][:-1]  # truncated package
    with pytest.raises(ValueError):
        PlanCommitment.from_dict(d, horizon=48)


def test_commitment_binds_everything() -> None:
    u, states, band = make_plan(seed=4)
    base = build_plan_commitment(u, states, band, start_step=20, meta=META).root
    u2 = u.copy()
    u2[50, 1] += 0.001
    assert build_plan_commitment(u2, states, band, start_step=20, meta=META).root != base
    u3 = u.copy()
    u3[19, 0] += 100.0  # executed prefix is not committed
    assert build_plan_commitment(u3, states, band, start_step=20, meta=META).root == base
    s2 = states.copy()
    s2[60, X["tes_soc"]] += 0.01
    assert build_plan_commitment(u, s2, band, start_step=20, meta=META).root != base
    b2 = band.copy()
    b2[30, 0] += 1.0
    assert build_plan_commitment(u, states, b2, start_step=20, meta=META).root != base
    m2 = MetaValues(META.model_hash, META.twin_version, kec(b"other report"), META.inputs_hash)
    assert build_plan_commitment(u, states, band, start_step=20, meta=m2).root != base
    assert build_plan_commitment(u, states, band, start_step=21, meta=META).root != base


def test_commitment_json_round_trip_and_tamper() -> None:
    u, states, band = make_plan(seed=5)
    c = build_plan_commitment(u, states, band, start_step=8, meta=META)
    d = json.loads(json.dumps(c.to_dict(with_proofs=True)))
    assert d["root"] == "0x" + c.root.hex()
    assert d["step_proofs"]["8"][-1] == "0x" + c.meta_root.hex()
    c2 = PlanCommitment.from_dict(d)
    assert c2.root == c.root and c2 == c
    np.testing.assert_allclose(c2.setpoint(40), np.round(u[40] * 1000) / 1000)
    # tampering with a leaf in the package changes the recomputed root; stored root is ignored
    d["step_leaves"][5]["u"][0] += 1
    assert PlanCommitment.from_dict(d).root != c.root
    assert not c.verify_step(13, root=PlanCommitment.from_dict(d).root)
    d["fixed_point"] = 100
    with pytest.raises(ValueError):
        PlanCommitment.from_dict(d)


def test_commitment_structure_checks() -> None:
    u, states, band = make_plan(seed=6)
    c = build_plan_commitment(u, states, band, start_step=90, meta=META)
    with pytest.raises(KeyError):
        c.step_leaf(89)
    with pytest.raises(KeyError):
        c.step_proof(96)
    with pytest.raises(KeyError):
        c.meta_proof("NOPE")
    leaves = list(c.step_leaves)
    with pytest.raises(ValueError):
        PlanCommitment(90, tuple(leaves[1:]), c.meta_leaves)  # gap at step 90
    with pytest.raises(ValueError):
        PlanCommitment(90, tuple(leaves), tuple(reversed(c.meta_leaves)))
    with pytest.raises(ValueError):
        PlanCommitment(90, (), c.meta_leaves)
    assert c.meta == META


# ---- cross-check against OpenZeppelin's Solidity code on an in-process chain -------------------
# Runs offline when solc 0.8.28 is already installed (py-solc-x) and OpenZeppelin Contracts are in
# contracts/node_modules (track L-b sets both up); skipped otherwise, never downloads anything.

OZ_DIR = Path(__file__).resolve().parents[2] / "contracts/node_modules/@openzeppelin/contracts"

HARNESS_SRC = r"""
// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";
import {Hashes} from "@openzeppelin/contracts/utils/cryptography/Hashes.sol";
import {EIP712} from "@openzeppelin/contracts/utils/cryptography/EIP712.sol";
import {ECDSA} from "@openzeppelin/contracts/utils/cryptography/ECDSA.sol";

contract LedgerHarness is EIP712 {
    bytes32 public constant PLAN_APPROVAL_TYPEHASH = keccak256(
        "PlanApproval(bytes32 planId,bytes32 root,uint64 validFrom,uint64 validTo,"
        "bytes32 twinVersion,bytes32 modelHash,bytes32 reportHash)"
    );
    constructor() EIP712("VeriTwin", "1") {}
    function verify(bytes32[] calldata proof, bytes32 root, bytes32 leaf)
        external pure returns (bool) { return MerkleProof.verify(proof, root, leaf); }
    function nodeHash(bytes32 a, bytes32 b) external pure returns (bytes32) {
        return Hashes.commutativeKeccak256(a, b);
    }
    function stepLeaf(uint16 t, int64[6] calldata u, int64[7] calldata xhat,
        int64[3] calldata band) external pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(t, u, xhat, band))));
    }
    function metaLeaf(string calldata key, bytes32 value) external pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(keccak256(bytes(key)), value))));
    }
    function evidenceLeaf(bytes32 pid, uint16 t, int64[6] calldata u, int64[3] calldata y,
        int64[3] calldata dev, bool pass) external pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(pid, t, u, y, dev, pass))));
    }
    function planId(string calldata site, string calldata date, uint16 startStep,
        uint32 revision) external pure returns (bytes32) {
        return keccak256(abi.encode(site, date, startStep, revision));
    }
    function approvalDigest(bytes32 pid, bytes32 root, uint64 validFrom, uint64 validTo,
        bytes32 twinVersion, bytes32 modelHash, bytes32 reportHash)
        external view returns (bytes32) {
        return _hashTypedDataV4(keccak256(abi.encode(PLAN_APPROVAL_TYPEHASH, pid, root,
            validFrom, validTo, twinVersion, modelHash, reportHash)));
    }
    function recover(bytes32 digest, bytes calldata sig) external pure returns (address) {
        return ECDSA.recover(digest, sig);
    }
}
"""


@pytest.fixture(scope="module")
def oz_harness():
    """Deploy the harness on eth-tester; returns (contract, chain_id)."""
    solcx = pytest.importorskip("solcx")
    if not OZ_DIR.is_dir():
        pytest.skip("OpenZeppelin contracts not installed under contracts/node_modules")
    if "0.8.28" not in {str(v) for v in solcx.get_installed_solc_versions()}:
        pytest.skip("solc 0.8.28 not installed (no download in tests)")
    from web3 import EthereumTesterProvider, Web3

    out = solcx.compile_standard(
        {
            "language": "Solidity",
            "sources": {"LedgerHarness.sol": {"content": HARNESS_SRC}},
            "settings": {
                "remappings": [f"@openzeppelin/contracts/={OZ_DIR}/"],
                "evmVersion": "cancun",
                "optimizer": {"enabled": True, "runs": 200},
                "outputSelection": {"*": {"*": ["abi", "evm.bytecode.object"]}},
            },
        },
        solc_version="0.8.28",
        allow_paths=[str(OZ_DIR)],
    )
    art = out["contracts"]["LedgerHarness.sol"]["LedgerHarness"]
    w3 = Web3(EthereumTesterProvider())
    factory = w3.eth.contract(abi=art["abi"], bytecode=art["evm"]["bytecode"]["object"])
    tx = factory.constructor().transact({"from": w3.eth.accounts[0]})
    receipt = w3.eth.wait_for_transaction_receipt(tx)
    return w3.eth.contract(address=receipt.contractAddress, abi=art["abi"]), w3.eth.chain_id


def test_onchain_plan_commitment_matches_openzeppelin(oz_harness) -> None:
    h, _ = oz_harness
    u, states, band = make_plan(seed=21)
    c = build_plan_commitment(u, states, band, start_step=13, meta=META)
    for t in (13, 14, 50, 94, 95):
        leaf = c.step_leaf(t)
        sol_leaf = h.functions.stepLeaf(t, list(leaf.u), list(leaf.xhat), list(leaf.band)).call()
        assert bytes(sol_leaf) == leaf.hash()
        assert h.functions.verify(c.step_proof(t), c.root, leaf.hash()).call()
        other = c.step_leaf(t + 1 if t < 95 else t - 1).hash()
        assert not h.functions.verify(c.step_proof(t), c.root, other).call()
    for key in META_KEYS:
        ml = c.meta_leaf(key)
        assert bytes(h.functions.metaLeaf(key, ml.value).call()) == ml.hash()
        assert h.functions.verify(c.meta_proof(key), c.root, ml.hash()).call()
    assert bytes(h.functions.nodeHash(c.step_root, c.meta_root).call()) == c.root
    assert bytes(h.functions.planId("VeriTwin reference factory", "2026-10-12", 13, 2).call()) == (
        plan_id("VeriTwin reference factory", "2026-10-12", 13, 2)
    )


def test_onchain_evidence_root_matches_openzeppelin(oz_harness) -> None:
    h, _ = oz_harness
    pid = plan_id("site", "2026-10-12", 0, 0)
    leaves = [
        EvidenceLeaf.build(
            pid,
            t,
            [100.0 + t, 7.0, -20.0, 1.0, 0.5, 0.0],
            [300.0 + t % 4, 0.5, 0.6],
            [302.0, 0.5, 0.58],
            (1500, 10, 25),
        )
        for t in steps_of_hour(7)
    ]
    assert [e.passed for e in leaves] == [False, True, True, True]  # dev 2.0, 1.0, 0.0, 1.0 kW
    tree = evidence_tree(leaves)
    for k, e in enumerate(leaves):
        sol = h.functions.evidenceLeaf(
            pid, e.t, list(e.u_applied), list(e.y), list(e.dev), e.passed
        ).call()
        assert bytes(sol) == e.hash()
        assert h.functions.verify(tree.proof(k), tree.root, e.hash()).call()


def test_onchain_approval_digest_and_recover(oz_harness) -> None:
    from veritwin.ledger.signing import (
        PlanApproval,
        approval_digest,
        make_dev_keys,
        sign_approval,
    )

    h, chain_id = oz_harness
    u, states, band = make_plan(seed=22)
    c = build_plan_commitment(u, states, band, start_step=0, meta=META)
    pid = plan_id("VeriTwin reference factory", "2026-10-12", 0, 0)
    a = PlanApproval.from_commitment(pid, c, 1_791_830_000, 1_791_916_400)
    kw = {"chain_id": chain_id, "verifying_contract": h.address}
    digest = approval_digest(a, **kw)
    sol_digest = h.functions.approvalDigest(
        a.plan_id, a.root, a.valid_from, a.valid_to, a.twin_version, a.model_hash, a.report_hash
    ).call()
    assert bytes(sol_digest) == digest
    for key in make_dev_keys(seed=2).approvers:
        sig = sign_approval(key, a, **kw)
        assert h.functions.recover(digest, sig).call() == key.address
