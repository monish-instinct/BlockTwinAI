"""Online recalibration (M14) on emulator telemetry. Offline (synthetic weather)."""

from __future__ import annotations

import pandas as pd
import pytest

from veritwin.data.telemetry import TelemetryStore
from veritwin.recalibrate import (
    MAX_RUNTIME_S,
    RECAL_SUBSET,
    Recalibrator,
    copy_twin,
    telemetry_frame,
)
from veritwin.schema import FaultEvent
from veritwin.spec import PlantSpec, load_spec
from veritwin.twin import calibrate as cal
from veritwin.twin.model import TwinModel

FOULING = 1.0


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture(scope="module")
def fouled(spec: PlantSpec) -> pd.DataFrame:
    """Two days of telemetry from a plant whose chillers are fully fouled (COP -15 %)."""
    faults = {(0, d): tuple(FaultEvent("chiller_fouling", f"chiller{i + 1}", 0, 1, FOULING)
                            for i in range(spec.chillers.count)) for d in range(2)}
    return cal.generate_dataset(spec, (("2025-05-12", 2),), weather="synthetic", seed=7,
                                faults=faults)


def test_recalibration_tracks_fouling(spec: PlantSpec, fouled: pd.DataFrame) -> None:
    twin = TwinModel(spec)
    v0 = twin.version()
    rec = Recalibrator(spec, max_seconds=15.0)
    res = rec.recalibrate(twin, fouled)
    assert res.accepted and res.reason == "ok" and res.changed
    expected = 1.0 - spec.faults.chiller_fouling_cop_loss * FOULING
    assert res.params.cop_scale == pytest.approx(expected, abs=0.03)
    assert res.calibration is not None
    assert res.calibration.loss_after < 0.2 * res.calibration.loss_before
    assert res.twin_version == res.twin.version() != res.previous_version == v0
    assert res.seconds < MAX_RUNTIME_S
    assert res.n_steps == 192 and res.window_hours == pytest.approx(48.0)
    # only the subset moved; the input twin is untouched (not in place)
    assert twin.version() == v0
    new, old = res.params, twin.to_params()
    for name in ("tes_capacity_kwh", "pv_scale", "aux_kw_per_on", "bat_eff_ch"):
        assert getattr(new, name) == getattr(old, name)
    assert set(res.changes) == set(RECAL_SUBSET)
    assert rec.history[-1]["accepted"]


def test_window_selection_and_budget(spec: PlantSpec, fouled: pd.DataFrame) -> None:
    rec = Recalibrator(spec, window_hours=24.0, max_seconds=3.0)
    win = rec.select_window(fouled)
    assert len(win) == 97 and win.index.equals(fouled.index[-97:])
    twin = TwinModel(spec)
    res = rec.recalibrate(twin, fouled, in_place=True)
    assert res.n_steps == 96
    assert res.seconds < 10.0
    if res.accepted:  # in place: the input twin is the refitted one
        assert res.twin is twin and twin.version() == res.twin_version
    assert Recalibrator(spec, max_seconds=500.0).max_seconds == MAX_RUNTIME_S


def test_insufficient_data_keeps_twin(spec: PlantSpec, fouled: pd.DataFrame) -> None:
    twin = TwinModel(spec)
    res = Recalibrator(spec, min_hours=6.0).recalibrate(twin, fouled.iloc[-10:])
    assert not res.accepted and res.reason == "insufficient_data"
    assert res.twin is twin and not res.changed and res.calibration is None


def test_no_improvement_on_matching_twin_keeps_version(spec: PlantSpec,
                                                       fouled: pd.DataFrame) -> None:
    """A demanding improvement threshold rejects the refit and leaves the twin unchanged."""
    twin = TwinModel(spec)
    res = Recalibrator(spec, max_seconds=2.0, min_improvement=0.999).recalibrate(
        twin, fouled, in_place=True)
    assert not res.accepted and res.reason in ("no_improvement", "budget_exhausted")
    assert twin.version() == res.previous_version == res.twin_version


def test_inputs_and_helpers(spec: PlantSpec, fouled: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        Recalibrator(spec, params_subset=("not_a_param",))
    with pytest.raises(ValueError):
        Recalibrator(spec, base_load="guess")
    with pytest.raises(ValueError):
        Recalibrator(spec, window_hours=4.0, min_hours=6.0)
    twin = TwinModel(spec)
    twin2 = copy_twin(twin)
    assert twin2 is not twin and twin2.version() == twin.version()
    assert telemetry_frame(fouled) is fouled
    store = TelemetryStore()
    assert telemetry_frame(store).empty


def test_fit_crash_in_place_keeps_twin(spec: PlantSpec, fouled: pd.DataFrame,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Review finding: a non-ValueError inside the fit used to escape and could leave an
    in-place twin half-updated; now the current twin is kept and the result says why."""
    import veritwin.recalibrate as R

    def boom(model, *a, **k):  # type: ignore[no-untyped-def]
        import dataclasses

        model.set_params(dataclasses.replace(model.to_params(), cop_scale=0.123))
        raise RuntimeError("solver blew up")

    monkeypatch.setattr(R, "calibrate_window", boom)
    twin = TwinModel(spec)
    v0 = twin.version()
    res = Recalibrator(spec, max_seconds=2.0).recalibrate(twin, fouled, in_place=True)
    assert not res.accepted and res.reason.startswith("fit_failed: RuntimeError")
    assert twin.version() == v0 == res.twin_version


def test_budget_exhausted_before_any_step_is_not_accepted(
        spec: PlantSpec, fouled: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review finding: under heavy CPU load the fit could end with loss_after == loss_before
    and unchanged parameters, yet be reported as accepted (reason "ok", no new version)."""
    import veritwin.recalibrate as R
    from veritwin.twin.calibrate import CalibrationResult

    real = R.calibrate_window

    def no_steps(model, *a, **k):  # type: ignore[no-untyped-def]
        res = real(model, *a, **{**k, "adam_iters": 0, "lbfgs_iters": 0})
        assert isinstance(res, CalibrationResult)
        return res

    monkeypatch.setattr(R, "calibrate_window", no_steps)
    twin = TwinModel(spec)
    res = Recalibrator(spec, max_seconds=2.0).recalibrate(twin, fouled)
    assert not res.accepted and res.reason == "budget_exhausted"
    assert res.twin_version == res.previous_version
