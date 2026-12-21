"""
Pillow-plate geometry model and its input parameters.
"""

import math
import pathlib
from dataclasses import dataclass

import yaml

from .base import Geometry, GeometryParameters


@dataclass
class PillowPlateGeometryParameters(GeometryParameters):
    """Pillow-plate geometry input parameters.

    Attributes:
        length (float): Plate length, flow direction, [m].
        height (float): Plate height, [m].
        n_pcm_layers (int): Number of PCM layers in the stack, [-].
        spacing (float): PCM layer thickness, [m].
        plate_thickness (float): Separating-plate thickness, [m].
        htf_gap (float): HTF channel gap, [m].
        spot_diameter (float): Pillow-plate spot-weld diameter, [m].
        pitch_transversal (float): Transversal spot-weld pitch, [m].
        pitch_longitudinal (float): Longitudinal spot-weld pitch, [m].
        feet_height (float): Pillow-plate feet height, [m].
        end_layer_thickness (float | None): Thickness of the PCM end layers
            in the volume correction (V_alg), [m]. None uses `spacing`.
    """

    length: float
    height: float
    n_pcm_layers: int
    spacing: float
    plate_thickness: float
    htf_gap: float
    spot_diameter: float
    pitch_transversal: float
    pitch_longitudinal: float
    feet_height: float
    end_layer_thickness: float | None = None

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

        if any(
            x <= 0
            for x in (
                self.spot_diameter,
                self.pitch_transversal,
                self.pitch_longitudinal,
                self.feet_height,
            )
        ):
            raise ValueError("Pillow plate parameters must be positive")

        if self.end_layer_thickness is not None and self.end_layer_thickness <= 0:
            raise ValueError("end_layer_thickness must be positive")

    @classmethod
    def from_YAML(cls, path: str | pathlib.Path) -> "PillowPlateGeometryParameters":
        path = pathlib.Path(path)
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        params = cls(**data)
        params.validate()
        return params


class PillowPlateGeometry(Geometry):
    """
    Pillow-plate geometry model based on the original analytical formulation.
    """

    def __init__(self, params: PillowPlateGeometryParameters):
        self.params = params

    @property
    def geometry_correction_factors(self):
        """
        PCM, HTF, and plate correction factors [-].
        """

        S_T = self.params.pitch_transversal
        S_L = self.params.pitch_longitudinal
        d_sp = self.params.spot_diameter
        H = self.params.height
        b = self.params.spacing
        b_pl = self.params.plate_thickness
        h_fee = self.params.feet_height

        # Pillow-plate volumes
        S_D = ((S_T / 2) ** 2 + S_L**2) ** 0.5
        phi_a = 1 - (math.pi * d_sp**2) / (4 * S_T * S_L)
        f_sp = 1.37 * phi_a**2.58

        a_Vnr = 0.1 * (S_T / (2 * S_L)) ** 2 - 0.18 * (S_T / (2 * S_L)) + 0.19
        V_i = a_Vnr * S_D**2 * d_sp * f_sp

        A_0 = (S_T * S_L) / 2 - (math.pi * d_sp**2) / 8
        a_wnr = 3.12 * (S_T / (2 * S_L)) ** 2 - 5.74 * (S_T / (2 * S_L)) + 3.08
        A_wi = a_wnr * (d_sp**2 / S_D**2) * A_0 + A_0

        A_SP = 0.125 * math.pi * d_sp**2
        A_w0 = A_wi + A_SP

        V_P = A_w0 * b_pl
        V_ptt = (S_T * S_L / 2) * (H / 2 + b_pl)
        V_0 = V_ptt - V_i - V_P

        # Reference flat-plate volumes
        V_ifp = S_L * (S_T / 2) * (d_sp / 2)
        V_Pfp = S_L * (S_T / 2) * b_pl
        V_0fp = S_L * (S_T / 2) * ((H - d_sp) / 2)

        # Stack-level PCM correction
        w = (
            b * self.params.n_pcm_layers
            + self.params.htf_gap * (self.params.n_pcm_layers - 1)
            + 2 * b_pl * (self.params.n_pcm_layers - 1)
        )

        rtv_PCM = V_0 / V_0fp

        b_end = self.params.end_layer_thickness
        if b_end is None:
            b_end = b
        V_alg = 2 * (w * H * b_end)

        V_afe = h_fee * w * self.params.length

        V_app = (rtv_PCM - 1) * (
            self.params.length * self.params.n_pcm_layers * (H * b_pl)
        )

        V_add = V_alg + V_afe + V_app

        crv_PCM = 1 + V_add / (self.params.length * self.params.n_pcm_layers * (H * b))

        # HTF & plate corrections
        crv_HTF = V_i / V_ifp
        crv_plate = V_P / V_Pfp

        # Applicability checks
        ratio = S_T / (2 * S_L)
        if not (d_sp / (2 * S_L) < ratio <= 1):
            raise ValueError(
                "Pillow-plate correlation not applicable: requires "
                "d_sp / (2*S_L) < S_T / (2*S_L) <= 1"
            )
        if not (d_sp / S_T < ratio <= 1):
            raise ValueError(
                "Pillow-plate correlation not applicable: requires "
                "d_sp / S_T < S_T / (2*S_L) <= 1"
            )

        return crv_PCM, crv_HTF, crv_plate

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
            * (self.params.height + self.corrected_htf_gap)
        )

    @property
    def heat_transfer_perimeter(self) -> float:
        """
        Heated perimeter, PCM-facing walls only [m].
        """
        return (self.params.n_pcm_layers - 1) * 2.0 * self.params.height

    @property
    def flow_area(self) -> float:
        """Effective HTF flow area [m²]."""
        return (
            self.params.height * self.corrected_htf_gap * (self.params.n_pcm_layers - 1)
        )

    @property
    def slab_length(self) -> float:
        """
        PCM conduction half-thickness [m].
        """
        return 0.5 * self.corrected_spacing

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
