"""
Wall (separating plate) parameters.
"""

import pathlib
from dataclasses import dataclass

import yaml


@dataclass
class WallParameters:
    """Thermophysical properties of the wall separating the HTF and the PCM.

    Attributes:
        k (float): Wall thermal conductivity, [W/m/K].
    """

    k: float

    def validate(self):
        if self.k <= 0:
            raise ValueError("Wall parameters must be positive")

    @classmethod
    def from_YAML(cls, path: str | pathlib.Path) -> "WallParameters":
        path = pathlib.Path(path)
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        params = cls(**data)
        params.validate()
        return params
