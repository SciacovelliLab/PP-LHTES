"""
System operating conditions.
"""

import pathlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import yaml


@dataclass
class SystemOperatingConditions:
    """How the system is run, as set by the rig/cycle, not by the materials.

    Attributes:
        mass_flow: HTF mass flow rate [kg/s], given either as a constant, as
            a `(mass_flows, times)` pair of arrays that is interpolated at the
            requested time, or as a callable of physical time in seconds.
        T_htf_in: HTF inlet temperature [K], given either as a constant, as a
            `(temperatures, times)` pair of arrays that is interpolated at the
            requested time, or as a callable of physical time in seconds. The
            times of a measured series are in seconds and must ascend.
        T_cold (float): Cold-side cycle temperature, [K]. Defines the fully
            discharged reference state (SoC = 0); must be below the PCM
            melting temperature.
        T_hot (float): Hot-side cycle temperature, [K]. Defines the fully
            charged reference state (SoC = 1); must be above the PCM melting
            temperature.
    """

    mass_flow: float | tuple | Callable[[float], float]
    T_htf_in: float | tuple | Callable[[float], float]
    T_cold: float
    T_hot: float

    @staticmethod
    def _evaluate(value, time):
        """Evaluate a constant, `(values, times)` series or callable at `time`."""
        if callable(value):
            return value(time)

        if isinstance(value, tuple):
            values, times = value
            return np.interp(time, times, values)

        return value

    def inlet_temperature(self, time=0.0):
        """Return the HTF inlet temperature at `time` [K].

        Args:
            time (float): Physical time in seconds. Ignored when `T_htf_in`
                is a constant.

        Returns:
            float: Inlet temperature [K].
        """
        return self._evaluate(self.T_htf_in, time)

    def mass_flow_rate(self, time=0.0):
        """Return the HTF mass flow rate at `time` [kg/s].

        Args:
            time (float): Physical time in seconds. Ignored when `mass_flow`
                is a constant.

        Returns:
            float: Mass flow rate [kg/s].
        """
        return self._evaluate(self.mass_flow, time)

    def validate(self):
        mass_flows = (
            self.mass_flow[0]
            if isinstance(self.mass_flow, tuple)
            else self.mass_flow_rate()
        )
        if np.any(np.asarray(mass_flows) <= 0):
            raise ValueError("HTF mass flow rate must be positive")

        if any(x <= 0 for x in (self.inlet_temperature(), self.T_cold, self.T_hot)):
            raise ValueError("HTF temperatures must be positive")

        if self.T_cold >= self.T_hot:
            raise ValueError("T_cold must be below T_hot")

    @classmethod
    def from_YAML(cls, path: str | pathlib.Path) -> "SystemOperatingConditions":
        path = pathlib.Path(path)
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        params = cls(**data)
        params.validate()
        return params
