"""
HTF parameters.
"""

import pathlib
from dataclasses import dataclass

import yaml


@dataclass
class HTFParameters:
    """Thermophysical properties of the HTF.

    Attributes:
        cp (float): HTF specific heat capacity, [J/kg/K].
        rho (float): HTF density, [kg/m^3].
        k (float): HTF thermal conductivity, [W/m/K].
        mu (float): HTF dynamic viscosity, [Pa*s].
    """

    cp: float
    rho: float
    k: float
    mu: float

    def validate(self):
        if any(
            x <= 0
            for x in (
                self.cp,
                self.rho,
                self.k,
                self.mu,
            )
        ):
            raise ValueError("HTF parameters must be positive")

    @classmethod
    def from_YAML(cls, path: str | pathlib.Path) -> "HTFParameters":
        path = pathlib.Path(path)
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        params = cls(**data)
        params.validate()
        return params
