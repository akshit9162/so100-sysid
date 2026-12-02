import numpy as np

from so100sysid.excite import multisine
from so100sysid.gap import gap_report
from so100sysid.model import load_model, nominal_params
from so100sysid.plant import SyntheticPlant

RATE = 30.0


def _trajs(model, delay_steps):
    plant = SyntheticPlant(model, nominal_params(model), noise_std=0.0, delay_steps=delay_steps)
    return [plant.record(multisine(model, 8.0, RATE, seed=s), RATE) for s in range(2)]


def test_gap_zero_for_identical():
    model = load_model()
    rep = gap_report(model, nominal_params(model), _trajs(model, 0), RATE)
    assert rep["mean_rmse_rad"] < 1e-9
    assert rep["lag_ms"] == [0.0] * 5
    assert len(rep["rmse_rad"]) == len(rep["max_err_rad"]) == 5


def test_gap_detects_delay():
    model = load_model()
    rep = gap_report(model, nominal_params(model), _trajs(model, 3), RATE)
    assert all(abs(lag - 100.0) <= 34.0 for lag in rep["lag_ms"])
    assert rep["mean_rmse_rad"] > 0.01
