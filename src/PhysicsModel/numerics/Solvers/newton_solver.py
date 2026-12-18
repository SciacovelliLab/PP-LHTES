"""
Damped Newton solver for sparse nonlinear systems `F(u) = 0`.
"""

import numpy as np
from scipy.sparse.linalg import spsolve


def newton_solve(fun, u0, rtol=1e-3, atol=0.0, max_iter=50, max_backtracks=8):
    """Solve `F(u) = 0` with a backtracking (damped) Newton method.

    Args:
        fun (callable): `fun(u) -> (F, J)`, the residual vector and its
            (sparse or dense) Jacobian at `u`.
        u0 (numpy.ndarray): Initial guess.
        rtol (float): Relative tolerance on `||F||_2`, measured against the
            residual of the initial guess.
        atol (float): Absolute tolerance on `||F||_2`, in the units of
            `F`; by default only `rtol` is used.
        max_iter (int): Maximum number of Newton iterations.
        max_backtracks (int): Maximum number of step halvings per iteration.

    Returns:
        tuple[numpy.ndarray, bool]: Last iterate and convergence flag.
    """

    u = np.array(u0, dtype=float, copy=True)

    for k in range(max_iter):

        F, J = fun(u)
        res_norm = np.linalg.norm(F, 2)

        if k == 0:
            res0 = res_norm if res_norm != 0 else 1.0

        if res_norm <= max(atol, rtol * res0):
            return u, True

        try:
            du = spsolve(J, -F)
        except np.linalg.LinAlgError:
            return u, False

        # Backtracking line search on the residual norm.
        alpha = 1.0
        for _ in range(max_backtracks):
            u_trial = u + alpha * du
            F_trial, _ = fun(u_trial)
            if np.linalg.norm(F_trial, 2) < res_norm:
                u = u_trial
                break
            alpha *= 0.5
        else:
            return u, False

    return u, False
