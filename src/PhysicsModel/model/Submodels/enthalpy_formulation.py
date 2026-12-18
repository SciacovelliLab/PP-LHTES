"""
Enthalpy formulation of the Stefan problem: governing equation of the PCM.

Transient conduction through the PCM slab thickness `y`, written for the
volumetric enthalpy `H` so that the moving melt front needs no tracking:

    dH/dt = d/dy( k(H) * dT(H)/dy ),        0 < y < delta

    wall      (y = 0):      -k dT/dy = h * (T_f - T)    (convective, HTF side)
    mid-plane (y = delta):     dT/dy = 0                (symmetry)
    initial   (t = 0):          H = H(T_0, f_0)

with `T_f` the local HTF temperature, `h` the overall HTF-to-PCM heat
transfer coefficient and `delta` the PCM conduction half-thickness.

This class provides the closures of that equation (isothermal melting at
`Tm`, between the solid- and liquid-side enthalpies `Hs` and `Hl`):

    T(H) = H / (rho_s cp_s)                 H < Hs   (solid)
         = Tm                               Hs <= H <= Hl   (mushy)
         = Tm + (H - Hl) / (rho_l cp_l)     H > Hl   (liquid)

    k(H) = k_s,  (1 - f) k_s + f k_l,  k_l  with melt fraction
    f = (H - Hs) / (Hl - Hs) in the mushy zone.
"""

import numpy as np


class EnthalpyFormulation:
    """Convert between enthalpy, temperature, and material properties."""

    def __init__(self, pcm):
        """Store the PCM material parameters.

        Args:
            pcm (PCMParameters): Material properties and enthalpy limits.
        """

        self.pcm = pcm

    def phase_from_enthalpy(self, H):
        """Classify the phase from enthalpy values.

        Args:
            H (numpy.ndarray): array of enthalpy values `(Ny,)`.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: Boolean masks for
            solid, mushy, and liquid regions.
        """

        H = np.asarray(H)

        solid = H < self.pcm.Hs
        liquid = H > self.pcm.Hl
        mushy = (~solid) & (~liquid)

        return solid, mushy, liquid

    def phase_from_temperature(self, T):
        """Classify the phase from temperature values.

        Args:
            T (numpy.ndarray): array of temperature values `(Ny,)`.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: Boolean masks for
            solid, mushy, and liquid regions.
        """

        T = np.asarray(T)

        solid = T < self.pcm.Tm
        liquid = T > self.pcm.Tm
        mushy = (~solid) & (~liquid)

        return solid, mushy, liquid

    def enthalpy_to_temperature(self, H):
        """Convert enthalpy to temperature.

        Args:
            H (numpy.ndarray): array of enthalpy values `(Ny,)`.

        Returns:
            numpy.ndarray: Temperature values with the same shape as `H`.
        """

        H = np.asarray(H)
        T = np.zeros_like(H)

        solid, mushy, liquid = self.phase_from_enthalpy(H)

        T[solid] = H[solid] / (self.pcm.rho_s * self.pcm.cp_s)

        T[liquid] = self.pcm.Tm + (H[liquid] - self.pcm.Hl) / (
            self.pcm.rho_l * self.pcm.cp_l
        )

        T[mushy] = self.pcm.Tm

        return T

    def enthalpy_to_melt_fraction(self, H):
        """Convert enthalpy to melt fraction.

        Args:
            H (numpy.ndarray): array of enthalpy values `(Ny,)`.

        Returns:
            numpy.ndarray: Melt fraction values between 0 and 1.
        """

        H = np.asarray(H, dtype=float)

        if self.pcm.Hl <= self.pcm.Hs:
            raise ValueError("pcm.Hl must be greater than pcm.Hs")

        melt_fraction = np.zeros_like(H, dtype=float)

        solid, mushy, liquid = self.phase_from_enthalpy(H)

        melt_fraction[solid] = 0.0
        melt_fraction[liquid] = 1.0
        melt_fraction[mushy] = (H[mushy] - self.pcm.Hs) / (self.pcm.Hl - self.pcm.Hs)

        return melt_fraction

    def temperature_to_enthalpy(self, T, melt_fraction=None):
        """Convert temperature to enthalpy.

        Args:
            T (numpy.ndarray): array of temperature values `(Ny,)`.
            melt_fraction (numpy.ndarray): array of melt fraction values `(Ny,)`.

        Returns:
            numpy.ndarray: Enthalpy values with the same shape as `T`.
        """

        T = np.asarray(T, dtype=float)
        H = np.zeros_like(T)

        solid, mushy, liquid = self.phase_from_temperature(T)

        if np.any(mushy):
            if melt_fraction is None:
                raise ValueError(
                    "Enthalpy is not uniquely defined at melting temperature"
                )
            else:
                if melt_fraction.shape != T.shape:
                    raise ValueError("melt_fraction must have the same shape as T")
                if np.any((melt_fraction[mushy] < 0) | (melt_fraction[mushy] > 1)):
                    raise ValueError("melt_fraction values must be between 0 and 1")
                H[mushy] = (1 - melt_fraction[mushy]) * self.pcm.Hs + melt_fraction[
                    mushy
                ] * self.pcm.Hl

        H[liquid] = self.pcm.Hl + self.pcm.rho_l * self.pcm.cp_l * (
            T[liquid] - self.pcm.Tm
        )

        H[solid] = self.pcm.rho_s * self.pcm.cp_s * T[solid]

        return H

    def enthalpy_to_conductivity(self, H):
        """Return conductivity from enthalpy.

        Args:
            H (numpy.ndarray): array of enthalpy values `(Ny,)`.

        Returns:
            numpy.ndarray: Conductivity values with the same shape as `H`.
        """

        H = np.asarray(H)
        k = np.zeros_like(H, dtype=float)

        solid, mushy, liquid = self.phase_from_enthalpy(H)

        k[solid] = self.pcm.k_s
        k[liquid] = self.pcm.k_l

        if np.any(mushy):
            melt_fraction = self.enthalpy_to_melt_fraction(H[mushy])
            # Smoothly blend conductivity through the latent interval so the
            # Newton solve does not see a discontinuous k_s -> k_l jump when a
            # node finishes melting.
            k[mushy] = (
                1.0 - melt_fraction
            ) * self.pcm.k_s + melt_fraction * self.pcm.k_l

        return k

    def dT_dH(self, H, epsilon=1e-16):
        """Return the derivative of temperature with respect to enthalpy.

        Args:
            H (numpy.ndarray): array of enthalpy values.
            epsilon (float): Small value used in the mushy region so that the derivative is never equal to zero
            (as otherwise it breaks the newton iteration scheme by division by zero).

        Returns:
            numpy.ndarray: Derivative values with the same shape as `H`.
        """

        H = np.asarray(H)
        dT = np.zeros_like(H)

        solid, mushy, liquid = self.phase_from_enthalpy(H)

        dT[solid] = 1.0 / (self.pcm.rho_s * self.pcm.cp_s)
        dT[liquid] = 1.0 / (self.pcm.rho_l * self.pcm.cp_l)

        dT[mushy] = epsilon

        return dT

    def dk_dH(self, H):
        """Return the derivative of conductivity with respect to enthalpy.

        Args:
            H (numpy.ndarray): array of enthalpy values `(Ny,)`.

        Returns:
            numpy.ndarray: Derivative values with the same shape as `H`.
        """
        H = np.asarray(H)
        dk = np.zeros_like(H, dtype=float)

        _, mushy, _ = self.phase_from_enthalpy(H)

        if np.any(mushy):
            dk[mushy] = (self.pcm.k_l - self.pcm.k_s) / (self.pcm.Hl - self.pcm.Hs)

        return dk

    def enthalpy_to_SoC(self, H, T_cold, T_hot):
        """
        Compute the State of Charge of a LHTES system.

        SoC is the fraction of total storable energy (sensible + latent)
        currently stored in the PCM, normalized between a fully discharged
        state at T_cold and a fully charged state at T_hot.

        Args:
                H (numpy.ndarray): array of enthalpy values `(Ny,)`.
                T_cold(float): Reference cold temperature, defines the fully discharged state (SoC = 0) [°C or K]
                T_hot (float): Reference hot temperature, defines the fully charged state (SoC = 1) [°C or K].
                    Must be above T_l (PCM fully molten at the fully charged state).
        pcm
        Returns
        -------
        SoC : float
            State of charge, clipped to [0, 1]
        """
        H_min, H_max = self._soc_reference_enthalpies(T_cold, T_hot)

        # Mean enthalpy of current PCM state (spatial average)
        H_mean = np.mean(H)

        SoC = (H_mean - H_min) / (H_max - H_min)

        return float(np.clip(SoC, 0.0, 1.0))

    def enthalpy_history_to_SoC(self, H_history, T_cold, T_hot):
        """State of charge at every time step of an enthalpy history.

        Same definition as `enthalpy_to_SoC`, applied to each time step: the
        enthalpy is averaged over every axis but the first (time).

        Args:
            H_history (array-like): Enthalpy history `(n_t, ...)` [J/m^3],
                e.g. the PCM field `(n_t, Nx, Ny)`, or the store-mean
                enthalpy `(n_t,)`.
            T_cold (float): Fully discharged reference temperature (SoC = 0) [K].
            T_hot (float): Fully charged reference temperature (SoC = 1) [K].

        Returns:
            numpy.ndarray: SoC [-], shape `(n_t,)`, clipped to [0, 1].
        """
        H_min, H_max = self._soc_reference_enthalpies(T_cold, T_hot)
        H_history = np.asarray(H_history, dtype=float)
        H_mean = H_history.reshape(H_history.shape[0], -1).mean(axis=1)
        return np.clip((H_mean - H_min) / (H_max - H_min), 0.0, 1.0)

    def _soc_reference_enthalpies(self, T_cold, T_hot):
        """Enthalpies of the fully discharged (`T_cold`) and fully charged
        (`T_hot`) reference states [J/m^3]."""
        if T_hot <= self.pcm.Tm:
            raise ValueError(
                f"T_hot = {T_hot:.2f} is not above T_l = {self.pcm.Tm:.2f}. "
                f"The fully charged reference state must be in the liquid phase."
            )
        if T_cold >= self.pcm.Tm:
            raise ValueError(
                f"T_cold = {T_cold:.2f} is not below T_s = {self.pcm.Tm:.2f}. "
                f"The fully discharged reference state must be in the solid phase."
            )
        H_min = self.temperature_to_enthalpy(np.atleast_1d(T_cold))[0]
        H_max = self.temperature_to_enthalpy(np.atleast_1d(T_hot))[0]
        return H_min, H_max

    def temperature_to_SoC(self, T, T_cold, T_hot, melt_fraction=None):
        """
        Compute the State of Charge of a LHTES system.

        SoC is the fraction of total storable energy (sensible + latent)
        currently stored in the PCM, normalized between a fully discharged
        state at T_cold and a fully charged state at T_hot.

        Each node is converted to enthalpy first and the enthalpies are then
        averaged (in `enthalpy_to_SoC`). Averaging the temperatures first would
        be wrong: H(T) jumps by the latent heat at Tm, so H(mean T) differs
        from mean H(T) whenever the nodes are not all in the same phase.

        Args:
            T (float or numpy.ndarray): PCM temperature(s) [K], scalar or `(Ny,)`.
            T_cold (float): Reference cold temperature, defines the fully
                discharged state (SoC = 0) [K]. Must be below Tm.
            T_hot (float): Reference hot temperature, defines the fully
                charged state (SoC = 1) [K]. Must be above Tm.
            melt_fraction (float or numpy.ndarray, optional): Melt fraction(s)
                [-], scalar or same shape as `T`. Required only where
                `T == Tm`, since the enthalpy is not unique there.

        Returns:
            float: State of charge, clipped to [0, 1].
        """
        T = np.atleast_1d(np.asarray(T, dtype=float))
        if melt_fraction is not None:
            melt_fraction = np.broadcast_to(
                np.asarray(melt_fraction, dtype=float), T.shape
            )
        H = self.temperature_to_enthalpy(T, melt_fraction=melt_fraction)

        return self.enthalpy_to_SoC(H, T_cold=T_cold, T_hot=T_hot)
