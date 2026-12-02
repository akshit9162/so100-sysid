import numpy as np

from so100sysid.excite import multisine
from so100sysid.identify import identify
from so100sysid.model import load_model, nominal_params
from so100sysid.plant import SyntheticPlant

RATE = 30.0
SCALE = {"damping": 1.8, "armature": 0.6, "frictionloss": 2.0, "kp": 0.7}


def _truth(model):
    p = nominal_params(model).copy()
    for field, s in SCALE.items():
        setattr(p, field, getattr(p, field) * s)
    return p


def _record(model, plant, n, seed0=0):
    return [plant.record(multisine(model, 8.0, RATE, seed=seed0 + i), RATE) for i in range(n)]


def test_identify_recovers_known_params():
    model = load_model()
    truth = _truth(model)
    plant = SyntheticPlant(model, truth, noise_std=0.0, delay_steps=0)
    res = identify(model, _record(model, plant, 3), nominal_params(model), RATE)
    damping_err = np.abs(res.params.damping / truth.damping - 1)
    assert np.all(damping_err[:4] < 0.15)
    # Wrist_Roll: joint damping (~0.18) is small next to the servo's velocity gain (~4.5),
    # so it is weakly identifiable; longer excitation (12 s) did not tighten it.
    assert damping_err[4] < 0.25
    assert np.all(np.abs(res.params.kp / truth.kp - 1) < 0.15)
    assert res.cost < 0.01 * res.history[0]


def test_identify_with_noise_reduces_cost():
    model = load_model()
    plant = SyntheticPlant(model, _truth(model), noise_std=0.002, delay_steps=0, seed=1)
    res = identify(model, _record(model, plant, 3), nominal_params(model), RATE, max_nfev=15)
    assert res.cost < 0.1 * res.history[0]


def test_plant_noise_seeded():
    model = load_model()
    u = multisine(model, 2.0, RATE, seed=0)
    a = SyntheticPlant(model, _truth(model), noise_std=0.01, seed=5).record(u, RATE)
    b = SyntheticPlant(model, _truth(model), noise_std=0.01, seed=5).record(u, RATE)
    assert np.array_equal(a.q, b.q) and a.source == "synthetic"


def test_parallel_jacobian_matches_serial():
    model = load_model()
    plant = SyntheticPlant(model, _truth(model), noise_std=0.0, delay_steps=0)
    trajs = [plant.record(multisine(model, 2.0, RATE, seed=0), RATE)]
    serial = identify(model, trajs, nominal_params(model), RATE, max_nfev=3, workers=1)
    parallel = identify(model, trajs, nominal_params(model), RATE, max_nfev=3, workers=4)
    assert np.allclose(serial.params.to_log_vector(), parallel.params.to_log_vector(), rtol=0, atol=1e-12)


def test_identify_fits_offset():
    # Logs whose Pitch zero sits 0.2 rad off the model's: q_sim = q_log + 0.2.
    from dataclasses import replace

    model = load_model()
    plant = SyntheticPlant(model, nominal_params(model), noise_std=0.0, delay_steps=0)
    shift = np.array([0.0, 0.2, 0.0, 0.0, 0.0])
    logs = [
        replace(tr, q=tr.q - shift, ctrl=tr.ctrl - shift)
        for tr in _record(model, plant, 3)
    ]
    res = identify(model, logs, nominal_params(model), RATE, fit_offsets=True, max_nfev=60)
    assert abs(res.offsets_rad[1] - 0.2) < 0.02
