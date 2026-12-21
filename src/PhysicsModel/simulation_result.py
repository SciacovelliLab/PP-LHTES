"""
Result of one `LHTESModel.solve` run: the solved fields and the quantities
derived from them, all as plain arrays.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SimulationResult:
    """Fields of one simulation, at every stored time step.

    Attributes:
        t (numpy.ndarray): Stored times [s], shape `(n_t,)`.
        x (numpy.ndarray): Axial face positions [m], shape `(Nx + 1,)`.
        y (numpy.ndarray): Through-thickness PCM node positions [m] (wall at
            `y = 0`), shape `(Ny,)`.
        H_pcm (numpy.ndarray): PCM volumetric enthalpy [J/m^3], shape
            `(n_t, Nx, Ny)`.
        T_pcm (numpy.ndarray): PCM temperature [K], shape `(n_t, Nx, Ny)`.
        melt_fraction (numpy.ndarray): PCM melt fraction [-], shape
            `(n_t, Nx, Ny)`.
        T_htf (numpy.ndarray): HTF temperature at the axial faces [K], shape
            `(n_t, Nx + 1)`; face `0` is the inlet, face `-1` the outlet.
        soc (numpy.ndarray): State of charge of the whole store [-], shape
            `(n_t,)`, against the `T_cold`/`T_hot` of the operating
            conditions.
    """

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    H_pcm: np.ndarray
    T_pcm: np.ndarray
    melt_fraction: np.ndarray
    T_htf: np.ndarray
    soc: np.ndarray

    @property
    def T_htf_in(self):
        """HTF inlet temperature [K], shape `(n_t,)`."""
        return self.T_htf[:, 0]

    @property
    def T_htf_out(self):
        """HTF outlet temperature [K], shape `(n_t,)`."""
        return self.T_htf[:, -1]
