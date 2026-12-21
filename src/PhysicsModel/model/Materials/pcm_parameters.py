"""
PCM parameters.
"""

import pathlib
from dataclasses import dataclass, field

import yaml


@dataclass
class PCMParameters:
    """Material properties for the phase change material (PCM).

    Attributes:
        rho_s (float): Solid density, [kg/m^3].
        rho_l (float): Liquid density, [kg/m^3].
        cp_s (float): Solid specific heat capacity, [J/kg/K].
        cp_l (float): Liquid specific heat capacity, [J/kg/K].
        k_s (float): Solid thermal conductivity, [W/m/K].
        k_l (float): Liquid thermal conductivity, [W/m/K].
        Tm (float): Melting temperature, [K].
        Lh (float): Latent heat, [J/kg].
        Hs (float): Volumetric enthalpy at the melting point, solid side, [J/m^3]. Derived.
        Hl (float): Volumetric enthalpy at the melting point, liquid side, [J/m^3]. Derived,
            with the latent enthalpy `rho_s * Lh` (latent heat of the solid PCM mass).
    """

    rho_s: float
    rho_l: float
    cp_s: float
    cp_l: float
    k_s: float
    k_l: float
    Tm: float
    Lh: float

    Hs: float = field(init=False)
    Hl: float = field(init=False)

    def __post_init__(self):
        self.Hs = self.rho_s * self.cp_s * self.Tm
        self.Hl = self.Hs + self.rho_s * self.Lh

    def validate(self):
        if any(
            x <= 0
            for x in (
                self.rho_s,
                self.rho_l,
                self.cp_s,
                self.cp_l,
                self.k_s,
                self.k_l,
                self.Tm,
                self.Lh,
            )
        ):
            raise ValueError("PCM parameters must be positive")

    @classmethod
    def from_YAML(cls, path: str | pathlib.Path) -> "PCMParameters":
        path = pathlib.Path(path)
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        params = cls(**data)
        params.validate()
        return params
