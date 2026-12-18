"""
Base geometry model.
"""

import pathlib

from abc import ABC, abstractmethod
from typing import Tuple


class GeometryParameters(ABC):
    """Abstract base class for geometry input parameter sets."""

    @abstractmethod
    def validate(self):
        """Check iF the input parameters are valid."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_YAML(cls, path: str | pathlib.Path) -> "GeometryParameters":
        raise NotImplementedError


class Geometry(ABC):
    """
    Abstract base class for device geometry models.
    """

    @property
    @abstractmethod
    def geometry_correction_factors(self) -> Tuple[float, float, float]:
        """PCM, HTF, and plate correction factors [-]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def corrected_spacing(self) -> float:
        """Corrected PCM layer thickness [m]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def corrected_plate_thickness(self) -> float:
        """Corrected separating-plate thickness [m]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def corrected_htf_gap(self) -> float:
        """Corrected HTF gap [m]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def pcm_cross_section(self) -> float:
        """Effective PCM cross-sectional area [m²]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def wetted_perimeter(self) -> float:
        """Effective HTF wetted perimeter [m]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def heat_transfer_perimeter(self) -> float:
        """Heated perimeter, PCM-facing walls only [m]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def flow_area(self) -> float:
        """Effective HTF flow area [m²]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def slab_length(self) -> float:
        """PCM conduction half-thickness [m]."""
        raise NotImplementedError

    @property
    @abstractmethod
    def hydraulic_diameter(self) -> float:
        """Hydraulic diameter of the rectangular HTF channels [m]."""
        raise NotImplementedError
