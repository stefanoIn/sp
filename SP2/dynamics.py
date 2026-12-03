"""Reflected Langevin simulation, extracted from the exploratory notebook."""

import numpy as np
from scipy.special import ndtr


def reflect_into_box(z, a, b):
    """Repeatedly reflect a finite scalar into [a, b], as in the notebook."""
    while z < a or z > b:
        z = 2*a - z if z < a else 2*b - z
    return z


def step_langevin_doublewell(
    x, eta=1e-2, a=-2.0, b=2.0, beta=1.0, rng=None,
    return_reflected=False,
):
    """Take one Euler step; optionally return whether its proposal left the box."""
    if rng is None:
        rng = np.random.default_rng()
    gradU = x*(x*x - 1)
    raw = x - eta*gradU + np.sqrt(2*eta/beta)*rng.normal()
    if not np.isfinite(raw):
        raise ValueError("Non-finite proposal; check the simulation parameters.")
    reflected = raw < a or raw > b
    next_x = reflect_into_box(raw, a, b)
    if return_reflected:
        return next_x, reflected
    return next_x


def simulate_langevin(
    T, eta=0.01, beta=1.0, seed=12, x0=0.0,
    a=-2.0, b=2.0, sub_idx=1,
):
    """Return full states (T+1, 1), sampled states, and T reflection flags.

    Flag t describes the original transition from state t to state t+1.
    Subsampling occurs after simulation and does not change these flags.
    """
    if not isinstance(T, (int, np.integer)) or T < 1:
        raise ValueError("T must be a positive integer.")
    if not isinstance(sub_idx, (int, np.integer)) or not 1 <= sub_idx <= T:
        raise ValueError("sub_idx must be an integer between 1 and T.")
    if not all(np.isfinite(v) for v in (eta, beta, x0, a, b)):
        raise ValueError("Simulation parameters must be finite.")
    if eta <= 0 or beta <= 0 or not a < b or not a <= x0 <= b:
        raise ValueError("Require eta > 0, beta > 0, a < b, and x0 in [a, b].")

    rng = np.random.default_rng(seed)
    trajectory = np.empty((T + 1, 1))
    reflected = np.empty(T, dtype=bool)
    trajectory[0, 0] = x0

    for t in range(T):
        trajectory[t + 1, 0], reflected[t] = step_langevin_doublewell(
            trajectory[t, 0], eta=eta, beta=beta, a=a, b=b,
            rng=rng, return_reflected=True,
        )

    return trajectory, trajectory[::sub_idx], reflected


def reflection_diagnostics(
    trajectory, reflected, eta, beta, a=-2.0, b=2.0,
    start=0, stop=None,
):
    """Summarize original simulation transitions in [start, stop).

    Pass the full, unsubsampled trajectory and its flags. Rates are fractions
    in [0, 1], not percentages. The default covers the entire trajectory.
    """
    states = np.asarray(trajectory).reshape(-1)
    flags = np.asarray(reflected, dtype=bool)
    T = len(states) - 1
    stop = T if stop is None else stop
    if flags.shape != (T,):
        raise ValueError("One reflection flag is required per original transition.")
    if not (isinstance(start, (int, np.integer))
            and isinstance(stop, (int, np.integer))
            and 0 <= start < stop <= T):
        raise ValueError("Require integer indices 0 <= start < stop <= T.")
    if eta <= 0 or beta <= 0 or not a < b:
        raise ValueError("Require eta > 0, beta > 0, and a < b.")

    s = states[start:stop]
    mu = s - eta * s * (s*s - 1)
    sigma = np.sqrt(2 * eta / beta)
    p_reflection = ndtr((a - mu) / sigma) + ndtr((mu - b) / sigma)

    return {
        "start_transition": int(start),
        "stop_transition_exclusive": int(stop),
        "n_transitions": int(stop - start),
        "injected_noise_variance": float(2 * eta / beta),
        "expected_reflection_fraction": float(p_reflection.mean()),
        "actual_reflection_fraction": float(flags[start:stop].mean()),
    }
