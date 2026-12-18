"""
Overall heat transfer coefficient correlations.
"""

import math


def nusselt(geometry, Re: float, Pr: float) -> float:
    """Nusselt number for laminar and turbulent flow in a rectangular channel.

    Args:
        geometry (Geometry): Plate geometry.
        Re (float): Reynolds number.
        Pr (float): Prandtl number.

    Returns:
        float: Nusselt number.
    """

    if Re < 2300:
        return 0.664 * math.sqrt(Re) * Pr ** (1.0 / 3.0)

    f = (0.79 * math.log(Re) - 1.64) ** (-2)

    return (
        (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * math.sqrt(f / 8) * (Pr ** (2 / 3) - 1))
    )


def heat_transfer_coefficient(geometry, htf, wall, mass_flow) -> float:
    """Overall HTF-to-PCM heat transfer coefficient [W/m2/K].

    Series combination of HTF convection and conduction through the wall.

    Args:
        geometry (Geometry): Plate geometry (flow area, wetted perimeter,
            corrected wall thickness).
        htf (HTFParameters): HTF thermophysical properties.
        wall (WallParameters): Wall thermophysical properties.
        mass_flow (float): HTF mass flow rate [kg/s].

    Returns:
        float: Heat transfer coefficient for the convective wall condition.
    """
    A_f = geometry.flow_area
    P_f = geometry.wetted_perimeter
    b_pl = geometry.corrected_plate_thickness

    v_f = mass_flow / (htf.rho * A_f)
    Lc = (4 * A_f) / P_f

    Pr = (htf.mu * htf.cp) / htf.k
    Re = (htf.rho * v_f * Lc) / htf.mu

    Nu = nusselt(geometry, Re, Pr)

    U_HTF = Nu * htf.k / Lc
    U_PLA = wall.k / b_pl

    return 1.0 / ((1.0 / U_HTF) + (1.0 / U_PLA))
