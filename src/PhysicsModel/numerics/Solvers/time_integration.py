"""
Time integration of ODE systems: `solve_ode` drives any one-step method
over `[0, t_end]`, either with a fixed step or with adaptive step-doubling
(Richardson) error control.
"""

import numpy as np


def solve_ode(
    step,
    state0,
    t_end,
    dt,
    adaptive=True,
    tol=1e-6,
    to_vector=None,
    dt_min=1e-8,
    safety=0.9,
    stop_condition=None,
):
    """Integrate a one-step method from `t = 0` to `t_end`.

    The state can be any object; `step` alone knows how to advance it.

    Adaptive mode compares one step of size `dt` with two steps of size
    `dt/2` (step doubling). The relative difference
    `||u_half - u_full|| / ||u_half||` is the error estimate; steps with
    error above `tol` are retried with a smaller `dt`, and accepted steps
    keep the more accurate two-half-step result. `dt` never exceeds its
    initial value.

    Args:
        step (callable): `step(state, t, dt) -> new_state`, or `None` if
            the step failed (e.g. Newton did not converge). Must not mutate
            `state`.
        state0: Initial state at `t = 0`.
        t_end (float): Final time.
        dt (float): Fixed step size, or initial and maximum step size in
            adaptive mode.
        adaptive (bool): Use adaptive step-doubling error control.
        tol (float): Error tolerance for adaptive step acceptance.
        to_vector (callable): Maps a state to a 1-D array for the error
            norm. Defaults to `numpy.asarray`.
        dt_min (float): Smallest allowed step before giving up.
        safety (float): Safety factor on the step-size update.
        stop_condition (callable): `stop_condition(state, t) -> bool`,
            checked after every accepted step; integration ends early (before
            `t_end`) at the first step where it returns True.

    Returns:
        tuple[list, numpy.ndarray]: Stored states (including `state0`) and
        the corresponding times. With `stop_condition`, the last stored
        state is the first one that satisfied it.

    Raises:
        RuntimeError: If a fixed step fails, or the adaptive step size
            underflows `dt_min`.
    """
    if to_vector is None:
        to_vector = np.asarray

    states = [state0]
    times = [0.0]
    state = state0

    if not adaptive:
        n_steps = int(t_end / dt)
        for k in range(1, n_steps + 1):
            tk = k * dt
            state = step(state, tk - dt, dt)
            if state is None:
                raise RuntimeError(f"Step failed at t = {tk:.1f} s.")
            states.append(state)
            times.append(tk)
            if stop_condition is not None and stop_condition(state, tk):
                break
        return states, np.asarray(times)

    dt_max = dt
    t = 0.0
    while t < t_end - 1e-9:
        dt = min(dt, t_end - t)
        while True:
            full = step(state, t, dt)
            half1 = step(state, t, 0.5 * dt) if full is not None else None
            half2 = (
                step(half1, t + 0.5 * dt, 0.5 * dt) if half1 is not None else None
            )

            if half2 is None:
                dt *= 0.5
                if dt < dt_min:
                    raise RuntimeError(f"dt underflow (step failure) at t = {t:.1f} s.")
                continue

            u_full = to_vector(full)
            u_half = to_vector(half2)
            denom = np.linalg.norm(u_half)
            error = np.linalg.norm(u_half - u_full) / (denom if denom > 0 else 1.0)

            if error <= tol:
                state = half2
                t += dt
                states.append(state)
                times.append(t)
                factor = (
                    2.0
                    if error == 0
                    else min(2.0, max(0.3, safety * (tol / error) ** 0.5))
                )
                dt = min(dt * factor, dt_max)
                break

            dt *= max(0.3, safety * (tol / error) ** 0.5)
            if dt < dt_min:
                raise RuntimeError(f"dt underflow (accuracy) at t = {t:.1f} s.")

        if stop_condition is not None and stop_condition(state, t):
            break

    return states, np.asarray(times)
