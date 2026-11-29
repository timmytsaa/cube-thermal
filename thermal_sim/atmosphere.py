"""U.S. Standard Atmosphere 1976 (NOAA-S/T 76-1562, NASA-TM-X-74335).

0 - 86 km geometric altitude: exact layer equations of the standard (geopotential altitude,
linear temperature lapse rates, hydrostatic pressure).  Above 86 km the standard's tabulated
density/temperature are log-interpolated (approximate; heating is negligible there).
"""
from __future__ import annotations

import math

import numpy as np

from .constants import G0, GAMMA_AIR, R_AIR

R0_GEOPOT = 6356766.0          # effective Earth radius for geopotential altitude [m]
_HB = [0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0]
_TB = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946]
_LB = [-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002]
_GMR = G0 / R_AIR              # 0.0341632 K/m

# base pressures computed from the layer equations (matches the standard's table)
_PB = [101325.0]
for _i in range(len(_LB)):
    _dh = _HB[_i + 1] - _HB[_i]
    if _LB[_i] == 0.0:
        _PB.append(_PB[-1] * math.exp(-_GMR * _dh / _TB[_i]))
    else:
        _PB.append(_PB[-1] * (_TB[_i] / (_TB[_i] + _LB[_i] * _dh)) ** (_GMR / _LB[_i]))

# USSA-1976 tabulated values above 86 km (geometric km, T [K], rho [kg/m^3])
_HI = np.array([
    [86, 186.87, 6.958e-6], [90, 186.87, 3.416e-6], [100, 195.08, 5.604e-7],
    [110, 240.00, 9.708e-8], [120, 360.00, 2.222e-8], [150, 634.39, 2.076e-9],
    [200, 854.56, 2.541e-10], [300, 976.01, 1.916e-11], [400, 995.83, 2.803e-12],
    [500, 999.24, 5.215e-13], [600, 999.85, 1.137e-13], [800, 999.99, 1.136e-14],
    [1000, 1000.0, 3.561e-15]])


def geopotential(z: float) -> float:
    return R0_GEOPOT * z / (R0_GEOPOT + z)


def sutherland_mu(T):
    """Dynamic viscosity of air [Pa s] (Sutherland law, USSA-1976 constants)."""
    return 1.458e-6 * T ** 1.5 / (T + 110.4)


def air_conductivity(T):
    """Thermal conductivity of air [W/m/K] (USSA-1976 formula)."""
    return 2.64638e-3 * T ** 1.5 / (T + 245.4 * 10 ** (-12.0 / T))


def atmosphere(z: float) -> dict:
    """Atmospheric state at geometric altitude z [m]: T [K], p [Pa], rho [kg/m^3], a [m/s], mu, k."""
    z = max(float(z), -5000.0)
    if z <= 86000.0:
        H = geopotential(z)
        i = 0
        while i < len(_LB) - 1 and H > _HB[i + 1]:
            i += 1
        dh = H - _HB[i]
        Tb, Lb, Pb = _TB[i], _LB[i], _PB[i]
        if Lb == 0.0:
            T = Tb
            p = Pb * math.exp(-_GMR * dh / Tb)
        else:
            T = Tb + Lb * dh
            p = Pb * (Tb / T) ** (_GMR / Lb)
        rho = p / (R_AIR * T)
    else:
        zk = min(z / 1000.0, 1000.0)
        T = float(np.interp(zk, _HI[:, 0], _HI[:, 1]))
        rho = float(np.exp(np.interp(zk, _HI[:, 0], np.log(_HI[:, 2]))))
        p = rho * R_AIR * T
    a = math.sqrt(GAMMA_AIR * R_AIR * T)
    return dict(T=T, p=p, rho=rho, a=a, mu=sutherland_mu(T), k=air_conductivity(T))


# Reference values from the published USSA-1976 tables (geometric altitude) used for validation.
USSA76_TABLE = [
    # z [m],   T [K],    p [Pa],      rho [kg/m^3]
    (0.0, 288.150, 101325.0, 1.2250),
    (1000.0, 281.651, 89874.6, 1.11166),
    (5000.0, 255.676, 54048.3, 0.736429),
    (10000.0, 223.252, 26499.9, 0.413510),
    (15000.0, 216.650, 12111.8, 0.194755),
    (20000.0, 216.650, 5529.30, 0.0889097),
    (25000.0, 221.552, 2549.22, 0.0400837),
    (30000.0, 226.509, 1197.03, 0.0184101),
    (40000.0, 250.350, 287.144, 0.00399566),
    (50000.0, 270.650, 79.7787, 0.00102688),
    (60000.0, 247.021, 21.9586, 3.09676e-4),
    (70000.0, 219.585, 5.22087, 8.28285e-5),
    (80000.0, 198.639, 1.05247, 1.84580e-5),
]
