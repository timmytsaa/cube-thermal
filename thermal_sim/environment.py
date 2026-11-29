"""On-orbit thermal environment: direct solar, Earth albedo and Earth IR (OLR) on flat faces.

Albedo and Earth-IR irradiance are obtained by numerically integrating the radiance of the
visible spherical cap of the Earth (Lambertian surface, uniform albedo / OLR).  For Earth IR
this reproduces the closed-form plate-to-sphere view factor (see viewfactors.plate_earth_vf),
which is used as an independent verification of the integrator.

Design environment values (typical, see Gilmore 2002 ch. 2 and Anderson, Justus & Batts,
NASA/TM-2001-211221 "Guidelines for the Selection of Near-Earth Thermal Environment
Parameters for Spacecraft Design"):
    solar 1322 (aphelion) .. 1414 (perihelion) W/m^2, albedo 0.25 .. 0.35, OLR 216 .. 258 W/m^2
The user should select mission-specific values (inclination and averaging time matter).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .constants import R_EARTH, SOLAR_CONSTANT


@dataclass
class EnvironmentCase:
    name: str = "Nominal"
    solar_flux: float = SOLAR_CONSTANT   # [W/m^2]
    albedo: float = 0.30                 # [-]
    earth_ir: float = 237.0              # outgoing long-wave radiation at Earth surface [W/m^2]

    def to_dict(self):
        return asdict(self)


ENV_PRESETS = {
    "cold": EnvironmentCase("Cold", 1322.0, 0.25, 216.0),
    "nominal": EnvironmentCase("Nominal", 1361.0, 0.30, 237.0),
    "hot": EnvironmentCase("Hot", 1414.0, 0.35, 258.0),
}


class EarthCapIntegrator:
    """Quadrature over the Earth cap visible from altitude h.

    Gauss-Legendre in the Earth-central angle psi (0..psi_max) and uniform in azimuth phi.
    Local frame: +z through the sub-satellite point, satellite at (0, 0, R+h).
    """

    def __init__(self, altitude: float, n_psi: int = 40, n_phi: int = 80, R: float = R_EARTH):
        self.altitude = altitude
        self.R = R
        r = R + altitude
        self.H = r / R
        psi_max = np.arccos(R / r)
        x, w = np.polynomial.legendre.leggauss(n_psi)
        psi = 0.5 * psi_max * (x + 1)
        wpsi = 0.5 * psi_max * w
        phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
        wphi = 2 * np.pi / n_phi
        PS, PH = np.meshgrid(psi, phi, indexing="ij")
        WP = np.repeat(wpsi[:, None], n_phi, 1) * wphi
        p_hat = np.stack([np.sin(PS) * np.cos(PH), np.sin(PS) * np.sin(PH), np.cos(PS)], -1).reshape(-1, 3)
        dA = (R * R * np.sin(PS) * WP).reshape(-1)
        d = R * p_hat - np.array([0, 0, r])
        D = np.linalg.norm(d, axis=1)
        d_hat = d / D[:, None]
        cos_e = np.clip(-(p_hat * d_hat).sum(1), 0, None)
        self.p_hat = p_hat
        self.d_hat = d_hat
        self.w = cos_e * dA / (np.pi * D * D)   # sum(w * cos_plate) == plate-Earth view factor

    def factors(self, normals_local: np.ndarray, sun_local: np.ndarray):
        """Return (F_ir, F_albedo) per face.

        Earth IR irradiance  = OLR * F_ir
        Albedo irradiance    = S * a * F_albedo   (F_albedo includes cos(solar zenith) weighting)
        """
        cos_p = np.clip(normals_local @ self.d_hat.T, 0, None)
        cz = np.clip(self.p_hat @ sun_local, 0, None)
        return cos_p @ self.w, cos_p @ (self.w * cz)

    def sphere_factors(self, sun_local: np.ndarray):
        """Orientation-averaged factors (small sphere / tumbling plate): 1/4 of the solid-angle integral."""
        cz = np.clip(self.p_hat @ sun_local, 0, None)
        return 0.25 * self.w.sum(), 0.25 * (self.w * cz).sum()


def local_frame(r_hat: np.ndarray) -> np.ndarray:
    """Rows = (e1, e2, r_hat): rotation from orbit frame to the cap-local frame."""
    a = np.array([0.0, 0.0, 1.0]) if abs(r_hat[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, r_hat)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(r_hat, e1)
    return np.vstack([e1, e2, r_hat])


def albedo_simple_factor(theta_nadir, H, cos_sza):
    """Classic engineering approximation: F_albedo ~= F_plate-Earth * max(cos(sub-solar angle),0)."""
    from .viewfactors import plate_earth_vf
    return plate_earth_vf(theta_nadir, H) * np.clip(cos_sza, 0, None)


def orbital_face_fluxes(orbit, attitude: str, normals_body: np.ndarray, env: EnvironmentCase,
                        n_steps: int = 360, integrator: EarthCapIntegrator | None = None):
    """Incident flux histories [W/m^2] on body-fixed faces over one orbit.

    Returns dict with keys: theta, t, eclipse, solar, albedo, ir (arrays n_steps x n_faces),
    plus orbit-frame positions and the Sun vector.
    """
    from .orbit import body_axes
    integ = integrator or EarthCapIntegrator(orbit.altitude)
    theta = np.linspace(0.0, 2 * np.pi, n_steps, endpoint=False)
    t = theta / (2 * np.pi) * orbit.period
    ecl = orbit.in_eclipse(theta)
    s = orbit.sun
    nf = normals_body.shape[0]
    sol = np.zeros((n_steps, nf))
    alb = np.zeros((n_steps, nf))
    ir = np.zeros((n_steps, nf))
    for k, th in enumerate(theta):
        r_hat = np.array([np.cos(th), np.sin(th), 0.0])
        Rl = local_frame(r_hat)
        s_loc = Rl @ s
        if attitude == "tumble":
            fir, falb = integ.sphere_factors(s_loc)
            sol[k] = 0.0 if ecl[k] else 0.25 * env.solar_flux
            ir[k] = env.earth_ir * fir
            alb[k] = env.solar_flux * env.albedo * falb
            continue
        B = body_axes(attitude, th, orbit)
        n_orb = normals_body @ B.T          # rows: face normals in orbit frame
        n_loc = n_orb @ Rl.T
        fir, falb = integ.factors(n_loc, s_loc)
        if not ecl[k]:
            sol[k] = env.solar_flux * np.clip(n_orb @ s, 0, None)
        ir[k] = env.earth_ir * fir
        alb[k] = env.solar_flux * env.albedo * falb
    return dict(theta=theta, t=t, eclipse=ecl, solar=sol, albedo=alb, ir=ir,
                positions=orbit.position(theta), sun=s, period=orbit.period)


class PeriodicTable:
    """Linear interpolation of a periodic table (rows = time samples)."""

    def __init__(self, t: np.ndarray, values: np.ndarray, period: float):
        self.t = np.asarray(t, float)
        self.v = np.asarray(values, float)
        self.period = float(period)
        self._tt = np.concatenate([self.t, [self.t[0] + period]])
        self._vv = np.concatenate([self.v, self.v[:1]], 0)

    def __call__(self, t: float) -> np.ndarray:
        tm = t % self.period
        k = int(np.searchsorted(self._tt, tm, side="right") - 1)
        k = min(max(k, 0), len(self._tt) - 2)
        f = (tm - self._tt[k]) / (self._tt[k + 1] - self._tt[k])
        return (1 - f) * self._vv[k] + f * self._vv[k + 1]

    def mean(self) -> np.ndarray:
        return self.v.mean(0)
