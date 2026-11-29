"""Circular-orbit geometry, beta angle, eclipse and spacecraft attitude.

Orbit frame (used throughout): origin at Earth centre, z = orbit normal (angular momentum),
x = projection of the Sun direction onto the orbit plane.  The Sun unit vector is therefore
s = (cos(beta), 0, sin(beta)) and the spacecraft position at orbit angle theta (measured from
the sub-solar "noon" point) is r = r_orb (cos theta, sin theta, 0).

References
  S. L. Rickman, "Introduction to Orbital Mechanics and Spacecraft Attitudes for Thermal
  Engineers", NASA TFAWS short course (eclipse fraction and beta angle formulas).
  D. A. Vallado, Fundamentals of Astrodynamics and Applications (J2 nodal regression).
  Astronomical Almanac low-precision solar coordinates (accuracy ~0.01 deg).
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np

from .constants import R_EARTH, MU_EARTH, J2_EARTH, R_EARTH_EQ


@dataclass
class CircularOrbit:
    altitude: float          # [m]
    beta: float              # beta angle [rad]
    R_planet: float = R_EARTH
    mu: float = MU_EARTH

    @property
    def radius(self) -> float:
        return self.R_planet + self.altitude

    @property
    def period(self) -> float:
        return 2 * np.pi * np.sqrt(self.radius ** 3 / self.mu)

    @property
    def sun(self) -> np.ndarray:
        return np.array([np.cos(self.beta), 0.0, np.sin(self.beta)])

    def position(self, theta) -> np.ndarray:
        theta = np.asarray(theta, float)
        return self.radius * np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], -1)

    def velocity_dir(self, theta) -> np.ndarray:
        theta = np.asarray(theta, float)
        return np.stack([-np.sin(theta), np.cos(theta), np.zeros_like(theta)], -1)

    def in_eclipse(self, theta) -> np.ndarray:
        """Cylindrical Earth-shadow model."""
        r = self.position(theta)
        s = self.sun
        proj = r @ s
        perp = np.linalg.norm(r - proj[..., None] * s, axis=-1)
        return (proj < 0) & (perp < self.R_planet)

    @property
    def beta_critical(self) -> float:
        return float(np.arcsin(self.R_planet / self.radius))

    def eclipse_fraction(self) -> float:
        return eclipse_fraction(self.altitude, self.beta, self.R_planet)


def eclipse_fraction(h: float, beta: float, R: float = R_EARTH) -> float:
    """Analytic eclipse fraction of a circular orbit (cylindrical shadow).

    f_E = (1/pi) * acos( sqrt(h^2 + 2 R h) / ((R + h) cos beta) ),  |beta| < beta*
    """
    beta_star = np.arcsin(R / (R + h))
    if abs(beta) >= beta_star:
        return 0.0
    return float(np.arccos(np.sqrt(h * h + 2 * R * h) / ((R + h) * np.cos(beta))) / np.pi)


# ----------------------------------------------------------------------------- Sun & beta
def julian_date(t: _dt.datetime) -> float:
    if t.tzinfo is not None:
        t = t.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    a = (14 - t.month) // 12
    y = t.year + 4800 - a
    m = t.month + 12 * a - 3
    jdn = t.day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    frac = (t.hour - 12) / 24 + t.minute / 1440 + (t.second + t.microsecond * 1e-6) / 86400
    return jdn + frac


def sun_vector_eci(jd: float):
    """Unit Sun vector in ECI (mean equator/equinox of date) and Sun-Earth distance [AU]."""
    n = jd - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4.0e-7 * n)
    s = np.array([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)])
    r_au = 1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)
    return s, float(r_au)


def raan_rate(altitude: float, inclination: float) -> float:
    """J2 nodal regression rate [rad/s] for a circular orbit."""
    a = R_EARTH_EQ + altitude
    n = np.sqrt(MU_EARTH / a ** 3)
    return -1.5 * n * J2_EARTH * (R_EARTH_EQ / a) ** 2 * np.cos(inclination)


def sso_inclination(altitude: float) -> float:
    """Sun-synchronous inclination [rad] for a circular orbit."""
    a = R_EARTH_EQ + altitude
    n = np.sqrt(MU_EARTH / a ** 3)
    target = 2 * np.pi / (365.2422 * 86400.0)
    c = -target / (1.5 * n * J2_EARTH * (R_EARTH_EQ / a) ** 2)
    return float(np.arccos(np.clip(c, -1, 1)))


def beta_angle(jd: float, inclination: float, raan: float) -> float:
    """Beta angle [rad] = angle between Sun vector and orbit plane."""
    s, _ = sun_vector_eci(jd)
    h = np.array([np.sin(inclination) * np.sin(raan), -np.sin(inclination) * np.cos(raan), np.cos(inclination)])
    return float(np.arcsin(np.clip(h @ s, -1, 1)))


def beta_history(start: _dt.datetime, days: float, altitude: float, inclination: float, raan0: float,
                 step_days: float = 1.0):
    """Beta angle over time including J2 regression of the ascending node."""
    jd0 = julian_date(start)
    d = np.arange(0, days + 1e-9, step_days)
    rr = raan_rate(altitude, inclination)
    betas = np.array([beta_angle(jd0 + di, inclination, raan0 + rr * di * 86400.0) for di in d])
    return d, betas


# ----------------------------------------------------------------------------- attitude
ATTITUDES = ("nadir", "sun", "inertial", "tumble")


def body_axes(attitude: str, theta: float, orbit: CircularOrbit) -> np.ndarray:
    """3x3 matrix whose columns are body X,Y,Z axes expressed in the orbit frame.

    nadir    : +Z zenith, +X velocity (ram), +Y orbit normal (LVLH)
    sun      : +Z toward the Sun, +Y along orbit normal component perpendicular to Sun
    inertial : body axes aligned with the orbit frame
    """
    if attitude == "nadir":
        r = np.array([np.cos(theta), np.sin(theta), 0.0])
        v = np.array([-np.sin(theta), np.cos(theta), 0.0])
        return np.column_stack([v, np.cross(r, v), r])
    if attitude == "sun":
        z = orbit.sun
        ref = np.array([0.0, 0.0, 1.0])
        y = ref - (ref @ z) * z
        if np.linalg.norm(y) < 1e-8:
            y = np.array([0.0, 1.0, 0.0])
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        return np.column_stack([x, y, z])
    if attitude == "inertial":
        return np.eye(3)
    raise ValueError(f"attitude {attitude!r} has no fixed axes (tumble is orientation-averaged)")
