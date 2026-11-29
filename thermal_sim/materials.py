"""Material and surface-coating property database.

Values are *typical* room-temperature engineering values compiled from:
  [1] D. G. Gilmore (ed.), Spacecraft Thermal Control Handbook Vol. I, 2nd ed., Aerospace Press, 2002,
      Appendix A (optical properties) and material tables.
  [2] J. H. Henninger, "Solar absorptance and thermal emittance of some common spacecraft
      thermal-control coatings", NASA RP-1121, 1984.
  [3] MatWeb / ASM Handbook (bulk metals and composites).

Optical properties depend strongly on process, thickness, ageing (UV/AO) and vendor.
Replace with measured values (e.g. from your coating supplier or alpha/epsilon
measurements) before using results for design margins.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Material:
    name: str
    rho: float   # density [kg/m^3]
    cp: float    # specific heat [J/kg/K] (room temperature)
    k: float     # thermal conductivity [W/m/K]
    cp_table: Optional[Tuple[Tuple[float, float], ...]] = None   # ((T [K], cp [J/kg/K]), ...) if T-dependent

    @property
    def diffusivity(self) -> float:
        return self.k / (self.rho * self.cp)

    def cp_at(self, T: float) -> float:
        """Specific heat at temperature T [K] (linear interpolation, clamped at the table ends)."""
        if not self.cp_table:
            return self.cp
        tab = np.asarray(self.cp_table, float)
        return float(np.interp(T, tab[:, 0], tab[:, 1]))


@dataclass(frozen=True)
class Coating:
    name: str
    alpha: float   # solar absorptance [-]
    eps: float     # hemispherical IR emittance [-]


MATERIALS = {m.name: m for m in [
    Material("Al 6061-T6", 2700.0, 896.0, 167.0),
    Material("Al 7075-T6", 2810.0, 960.0, 130.0),
    Material("Ti-6Al-4V", 4430.0, 526.0, 6.7),
    Material("Stainless 304", 8000.0, 500.0, 16.2),
    Material("Steel 4130", 7850.0, 477.0, 42.7),
    Material("Copper", 8960.0, 385.0, 401.0),
    Material("FR4 (PCB)", 1850.0, 1150.0, 0.29),
    Material("CFRP (through-thickness)", 1550.0, 1000.0, 0.8),
    Material("GFRP / fiberglass", 1900.0, 950.0, 0.35),
    Material("Kapton", 1420.0, 1090.0, 0.12),
    Material("Li-ion cell (effective)", 2500.0, 1000.0, 3.0),
    Material("Silica phenolic", 1700.0, 1100.0, 0.55),
    Material("Cork (P50-type)", 480.0, 1900.0, 0.08),
    # Special Metals Corp., INCONEL alloy 600 data sheet: cp at 21/100/200/.../800 degC
    Material("Inconel 600", 8470.0, 444.0, 14.9,
             cp_table=tuple((Tc + 273.15, c) for Tc, c in [(21, 444), (100, 465), (200, 486), (300, 502), (400, 519),
                                                           (500, 536), (600, 578), (700, 595), (800, 611)])),
]}

COATINGS = {c.name: c for c in [
    Coating("Black anodized Al", 0.88, 0.84),
    Coating("Clear anodized Al", 0.35, 0.80),
    Coating("Chromate conversion (Alodine)", 0.45, 0.12),
    Coating("Polished Al", 0.15, 0.05),
    Coating("White paint (AZ-93)", 0.15, 0.91),
    Coating("Black paint (Z306)", 0.95, 0.88),
    Coating("Silver Teflon (5 mil)", 0.08, 0.78),
    Coating("OSR (quartz mirror)", 0.07, 0.80),
    Coating("Aluminized Kapton (Kapton out)", 0.40, 0.65),
    Coating("Gold plating", 0.25, 0.03),
    Coating("GaAs solar cell (w/ coverglass)", 0.91, 0.85),
    Coating("Black body (ideal)", 1.00, 1.00),
    Coating("Gray body 0.5/0.5", 0.50, 0.50),
    Coating("Bare GFRP / paint (rocket)", 0.60, 0.85),
    # MinXSS-1 thermal-balance-tuned / reference values (Mason et al., Table 10)
    Coating("Silver Teflon (MinXSS tuned)", 0.09, 0.78),
    Coating("Delrin", 0.96, 0.87),
    Coating("MinXSS -X (half Ag-Teflon, half bare Al)", 0.06, 0.41),
]}


def material(name: str) -> Material:
    return MATERIALS[name]


def coating(name: str) -> Coating:
    return COATINGS[name]
