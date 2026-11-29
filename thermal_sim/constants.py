"""Physical constants (SI units).

Sources: CODATA 2018 (sigma), IERS/WGS-84 (Earth), Kopp & Lean 2011 (TSI).
"""

SIGMA = 5.670374419e-8          # Stefan-Boltzmann constant [W/m^2/K^4]
KELVIN = 273.15                 # 0 degC in K

R_EARTH = 6371.0e3              # mean Earth radius [m] (used for thermal / eclipse geometry)
R_EARTH_EQ = 6378.137e3         # WGS-84 equatorial radius [m] (used for J2 precession)
MU_EARTH = 3.986004418e14       # Earth gravitational parameter [m^3/s^2]
J2_EARTH = 1.08262668e-3        # Earth J2 zonal harmonic [-]

SOLAR_CONSTANT = 1361.0         # total solar irradiance at 1 AU [W/m^2] (Kopp & Lean 2011)
AU = 1.495978707e11             # astronomical unit [m]
T_SPACE = 2.7                   # deep-space background temperature [K]

G0 = 9.80665                    # standard gravity [m/s^2]

# Air (calorically perfect gas, US Standard Atmosphere 1976 values)
GAMMA_AIR = 1.4
R_AIR = 287.05287               # specific gas constant of dry air [J/kg/K]
CP_AIR = GAMMA_AIR * R_AIR / (GAMMA_AIR - 1.0)   # ~1004.7 J/kg/K
PR_AIR = 0.71                   # Prandtl number (approx. constant 200-1500 K)
