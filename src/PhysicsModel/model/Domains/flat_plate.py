"""
Flat-plate geometry model.
"""

import math
import pathlib
from dataclasses import dataclass

import yaml

from .base import Geometry, GeometryParameters


@dataclass
class FlatPlateGeometryParameters(GeometryParameters):
    """Flat-plate stack geometry input parameters.

    Attributes:
        length (float): Plate length, flow direction, [m].
        height (float): Plate height, [m].
        n_pcm_layers (int): Number of PCM layers in the stack, [-].
        spacing (float): PCM layer thickness, [m].
        plate_thickness (float): Separating-plate thickness, [m].
        htf_gap (float): HTF channel gap, [m].
    """

    length: float
    height: float
    n_pcm_layers: int
    spacing: float
    plate_thickness: float
    htf_gap: float

    def validate(self):
        if self.length <= 0 or self.height <= 0:
            raise ValueError("Geometry dimensions must be positive")

        if self.n_pcm_layers <= 1:
            raise ValueError("n_pcm_layers must be > 1")

        if any(
            x <= 0
            for x in (
                self.spacing,
                self.plate_thickness,
                self.htf_gap,
            )
        ):
            raise ValueError("Layer thicknesses must be positive")

    @classmethod
    def from_YAML(cls, path: str | pathlib.Path) -> "FlatPlateGeometryParameters":
        path = pathlib.Path(path)
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        params = cls(**data)
        params.validate()
        return params


class FlatPlateGeometry(Geometry):
    """
    Flat-plate stack geometry.
    """

    def __init__(self, params: FlatPlateGeometryParameters):
        self.params = params

    @property
    def geometry_correction_factors(self):
        return 1.0, 1.0, 1.0

    @property
    def corrected_spacing(self) -> float:
        """
        Corrected PCM layer thickness [m].
        """
        crv_PCM, _, _ = self.geometry_correction_factors
        return self.params.spacing * crv_PCM

    @property
    def corrected_plate_thickness(self) -> float:
        """
        Corrected separating-plate thickness [m].
        """
        _, _, crv_plate = self.geometry_correction_factors
        return self.params.plate_thickness * crv_plate

    @property
    def corrected_htf_gap(self) -> float:
        """
        Corrected HTF gap [m].
        """
        _, crv_htf, _ = self.geometry_correction_factors
        return self.params.htf_gap * crv_htf

    @property
    def pcm_cross_section(self) -> float:
        """
        Effective PCM cross-sectional area [m²].
        """
        return self.params.n_pcm_layers * self.params.height * self.corrected_spacing

    @property
    def wetted_perimeter(self) -> float:
        """
        Effective HTF wetted perimeter [m].
        """
        return (
            (self.params.n_pcm_layers - 1)
            * 2.0
            * (self.params.height + self.params.htf_gap)
        )

    @property
    def heat_transfer_perimeter(self) -> float:
        """
        Heated perimeter, PCM-facing walls only [m].
        """
        return (self.params.n_pcm_layers - 1) * 2.0 * self.params.height

    @property
    def flow_area(self) -> float:
        """
        Effective HTF flow area [m²].
        """
        return self.params.height * self.params.htf_gap * (self.params.n_pcm_layers - 1)

    @property
    def slab_length(self) -> float:
        """
        PCM conduction half-thickness [m].
        """
        return 0.5 * self.params.spacing

    @property
    def hydraulic_diameter(self) -> float:
        """
        Hydraulic diameter of the rectangular HTF channels [m].
        """
        return (
            4.0
            * self.params.htf_gap
            * self.params.height
            / (2.0 * (self.params.htf_gap + self.params.height))
        )
