"""Engineering aerodynamic-heating methods for rocket ascent (perfect-gas air).

Stagnation point (blunt nose / tip radius R_n)
  * Fay & Riddell (1958), J. Aeronaut. Sci. 25(2):73-85 — perfect-gas, Le = 1 form:
        q = 0.763 Pr^-0.6 (rho_w mu_w)^0.1 (rho_s mu_s)^0.4 sqrt(du_e/dx) (h_0 - h_w)
    with the modified-Newtonian velocity gradient du_e/dx = (1/R_n) sqrt(2 (p_s - p_inf)/rho_s).
  * Sutton & Graves (1971), NASA TR R-376: q = 1.7415e-4 sqrt(rho/R_n) V^3     (cross-check)
  * Detra, Kemp & Riddell (1957), Jet Propulsion 27: q = 17600/sqrt(R_n,ft) sqrt(rho/rho_SL)
    (V/26000 ft/s)^3.15 BTU/ft^2/s (cross-check, shock-tube data based)
Surface (cone / ogive / cylinder) stations
  * Eckert (1955) reference-temperature method, laminar (Blasius) or turbulent (Schultz-Grunow
    style power law) local skin friction + Reynolds analogy, Mangler factor for cones.
  * Cone edge conditions from the exact Taylor-Maccoll conical-flow solution.
All heating is expressed as q = h (T_r - T_w) so it can be coupled to the nodal network.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from functools import lru_cache

import numpy as np

from .atmosphere import atmosphere, sutherland_mu
from .constants import CP_AIR, GAMMA_AIR, PR_AIR, R_AIR

G = GAMMA_AIR


# ----------------------------------------------------------------------------- shock relations
def normal_shock(M1: float, g: float = G):
    """Return p2/p1, T2/T1, rho2/rho1, M2, p02/p01 for a normal shock."""
    M1s = M1 * M1
    p21 = 1 + 2 * g / (g + 1) * (M1s - 1)
    r21 = (g + 1) * M1s / ((g - 1) * M1s + 2)
    T21 = p21 / r21
    M2 = math.sqrt((1 + 0.5 * (g - 1) * M1s) / (g * M1s - 0.5 * (g - 1)))
    p0r = (r21 ** (g / (g - 1))) * (1 / p21) ** (1 / (g - 1))
    return p21, T21, r21, M2, p0r


def stagnation_state(M: float, p: float, T: float, g: float = G):
    """Stagnation pressure and temperature at the body stagnation point."""
    T0 = T * (1 + 0.5 * (g - 1) * M * M)
    if M <= 1.0:
        p0 = p * (1 + 0.5 * (g - 1) * M * M) ** (g / (g - 1))
    else:
        p21, T21, r21, M2, _ = normal_shock(M, g)
        p0 = p * p21 * (1 + 0.5 * (g - 1) * M2 * M2) ** (g / (g - 1))
    return p0, T0


def oblique_shock(M1: float, beta: float, g: float = G):
    """Deflection angle delta, M2, p2/p1, T2/T1, p02/p01 for shock angle beta [rad]."""
    Mn1 = M1 * math.sin(beta)
    p21, T21, r21, Mn2, p0r = normal_shock(Mn1, g) if Mn1 > 1 else (1.0, 1.0, 1.0, Mn1, 1.0)
    delta = math.atan(2 / math.tan(beta) * (M1 * M1 * math.sin(beta) ** 2 - 1) /
                      (M1 * M1 * (g + math.cos(2 * beta)) + 2))
    M2 = Mn2 / math.sin(beta - delta)
    return delta, M2, p21, T21, p0r


# ----------------------------------------------------------------------------- Taylor-Maccoll
def _tm_rhs(theta, vr, vt, g):
    A = 0.5 * (g - 1) * (1 - vr * vr - vt * vt)
    vr2 = (vt * vt * vr - A * (2 * vr + vt / math.tan(theta))) / (A - vt * vt)
    return vt, vr2


def _tm_cone_angle(M1: float, beta: float, g: float = G, n_steps: int = 120):
    """Integrate Taylor-Maccoll from the shock (angle beta) inward; return cone angle and V'_r there.

    Returns (nan, nan) if the integration meets the sonic singularity (strong-shock branch).
    """
    delta, M2, *_ = oblique_shock(M1, beta, g)
    Vp = (2 / ((g - 1) * M2 * M2) + 1) ** -0.5
    vr = Vp * math.cos(beta - delta)
    vt = -Vp * math.sin(beta - delta)
    th = beta
    h = -beta / n_steps
    while vt < 0 and th + h > 1e-6:
        try:
            k1 = _tm_rhs(th, vr, vt, g)
            k2 = _tm_rhs(th + h / 2, vr + h / 2 * k1[0], vt + h / 2 * k1[1], g)
            k3 = _tm_rhs(th + h / 2, vr + h / 2 * k2[0], vt + h / 2 * k2[1], g)
            k4 = _tm_rhs(th + h, vr + h * k3[0], vt + h * k3[1], g)
        except ZeroDivisionError:
            return float("nan"), float("nan")
        vr_n = vr + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        vt_n = vt + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        if vt_n >= 0:
            # cubic-accurate root of v_theta(theta) using Hermite interpolation would be overkill;
            # linear interpolation inside one small RK4 step is ample (step = beta/120).
            f = vt / (vt - vt_n)
            return th + f * h, vr + f * (vr_n - vr)
        th, vr, vt = th + h, vr_n, vt_n
    return 0.0, vr


def wedge_shock_angle(M1: float, delta: float, g: float = G):
    """Weak oblique-shock angle for a wedge of deflection delta [rad]; None if detached."""
    if M1 <= 1:
        return None
    M2s = M1 * M1
    sb2 = ((g + 1) * M2s / 4 - 1 + math.sqrt((g + 1) * ((g + 1) * M2s * M2s / 16 + (g - 1) * M2s / 2 + 1))) / (g * M2s)
    b_max = math.asin(math.sqrt(min(sb2, 1.0)))
    mu = math.asin(1 / M1)
    if oblique_shock(M1, b_max, g)[0] < delta:
        return None
    a, b = mu + 1e-9, b_max
    for _ in range(60):
        m = 0.5 * (a + b)
        if oblique_shock(M1, m, g)[0] < delta:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


@lru_cache(maxsize=4096)
def taylor_maccoll(M1: float, theta_c: float, g: float = G):
    """Exact conical-flow solution for a sharp cone of half angle theta_c [rad] at Mach M1.

    Returns dict(beta, M_c, pc_p1, Tc_T1) or None if the shock is detached.
    The weak-branch shock angle lies between the Mach angle and the (stronger) wedge shock
    angle for the same deflection; if the wedge shock is detached the weak branch is scanned.
    """
    if M1 <= 1.0:
        return None
    mu = math.asin(1 / M1)
    lo = mu + 1e-7
    f_lo = -theta_c
    hi = wedge_shock_angle(M1, theta_c, g)
    if hi is not None:
        f_hi = _tm_cone_angle(M1, hi, g)[0] - theta_c
    if hi is None or not (f_hi > 0):
        # scan the weak branch upward until the cone angle exceeds theta_c or starts to fall
        hi = None
        prev = -1.0
        for b in np.linspace(lo, math.radians(89.0), 90)[1:]:
            thc = _tm_cone_angle(M1, b, g)[0]
            if not (thc == thc) or thc < prev:      # nan or past the maximum -> detached
                return None
            if thc > theta_c:
                hi, f_hi = b, thc - theta_c
                break
            lo, f_lo, prev = b, thc - theta_c, thc
        if hi is None:
            return None
    # Illinois (modified regula falsi) iteration
    a, fa, b, fb = lo, f_lo, hi, f_hi
    side = 0
    for _ in range(60):
        c = (a * fb - b * fa) / (fb - fa)
        fc = _tm_cone_angle(M1, c, g)[0] - theta_c
        if abs(fc) < 1e-10 or abs(b - a) < 1e-10:
            break
        if (fc > 0) == (fb > 0):
            b, fb = c, fc
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb *= 0.5
            side = 1
    beta = c
    thc_, vr = _tm_cone_angle(M1, beta, g)
    Mc = math.sqrt(2 / ((g - 1) * (1 / (vr * vr) - 1)))
    delta, M2, p21, T21, p0r = oblique_shock(M1, beta, g)
    p01_p1 = (1 + 0.5 * (g - 1) * M1 * M1) ** (g / (g - 1))
    pc_p1 = p0r * p01_p1 / (1 + 0.5 * (g - 1) * Mc * Mc) ** (g / (g - 1))
    Tc_T1 = (1 + 0.5 * (g - 1) * M1 * M1) / (1 + 0.5 * (g - 1) * Mc * Mc)
    return dict(beta=beta, M_c=Mc, pc_p1=pc_p1, Tc_T1=Tc_T1)


class ConeTable:
    """Pre-computed Taylor-Maccoll edge conditions vs Mach for one cone angle (fast lookup)."""

    def __init__(self, theta_c: float, M_max: float = 12.0, n: int = 48):
        self.theta_c = theta_c
        Ms = np.concatenate([np.linspace(1.01, 3.0, 28), np.geomspace(3.1, M_max, n - 28)])
        rows = []
        for M in Ms:
            s = taylor_maccoll(float(round(M, 4)), theta_c)
            if s is not None:
                rows.append((M, s["M_c"] / M, s["pc_p1"], s["Tc_T1"]))
        self.tab = np.array(rows) if rows else np.zeros((0, 4))
        self.M_attach = float(self.tab[0, 0]) if rows else np.inf

    def edge(self, M: float):
        """Return (M_e, p_e/p_inf, T_e/T_inf).  Freestream edge if subsonic / detached."""
        if M < self.M_attach or len(self.tab) == 0:
            return M, 1.0, 1.0
        r = self.tab
        return (M * float(np.interp(M, r[:, 0], r[:, 1])), float(np.interp(M, r[:, 0], r[:, 2])),
                float(np.interp(M, r[:, 0], r[:, 3])))


# ----------------------------------------------------------------------------- stagnation heating
def fay_riddell(z: float, V: float, Rn: float, Tw: float):
    """Stagnation-point heat flux [W/m^2] and recovery temperature T0 [K] (perfect gas)."""
    atm = atmosphere(z)
    M = V / atm["a"]
    p0, T0 = stagnation_state(M, atm["p"], atm["T"])
    if V < 1.0:
        return 0.0, T0, 0.0
    rho_s = p0 / (R_AIR * T0)
    mu_s = sutherland_mu(T0)
    rho_w = p0 / (R_AIR * Tw)
    mu_w = sutherland_mu(Tw)
    due = math.sqrt(max(2 * (p0 - atm["p"]) / rho_s, 0.0)) / Rn
    coef = 0.763 * PR_AIR ** -0.6 * (rho_w * mu_w) ** 0.1 * (rho_s * mu_s) ** 0.4 * math.sqrt(due) * CP_AIR
    return coef * (T0 - Tw), T0, coef


def sutton_graves(rho: float, V: float, Rn: float, k: float = 1.7415e-4) -> float:
    """Cold-wall stagnation heat flux [W/m^2]."""
    return k * math.sqrt(rho / Rn) * V ** 3


def detra_kemp_riddell(rho: float, V: float, Rn: float) -> float:
    """Cold-wall stagnation heat flux [W/m^2] (Detra, Kemp & Riddell 1957)."""
    btu = 17600.0 / math.sqrt(Rn / 0.3048) * math.sqrt(rho / 1.225) * (V / 7924.8) ** 3.15
    return btu * 11356.53


# ----------------------------------------------------------------------------- surface heating
def eckert_heating(p_e: float, T_e: float, M_e: float, x: float, Tw: float, regime: str = "auto",
                   Re_transition: float = 5e5, cone: bool = False):
    """Eckert reference-temperature flat-plate/cone heat-transfer coefficient.

    Returns dict(h [W/m^2/K], T_r [K], Re_x, turbulent) with q = h (T_r - T_w).
    """
    u_e = M_e * math.sqrt(G * R_AIR * T_e)
    rho_e = p_e / (R_AIR * T_e)
    mu_e = sutherland_mu(T_e)
    Re_x = rho_e * u_e * x / mu_e if mu_e > 0 else 0.0
    turb = (regime == "turbulent") or (regime == "auto" and Re_x > Re_transition)
    if u_e < 1e-3 or x <= 0:
        return dict(h=0.0, T_r=T_e, Re_x=0.0, turbulent=turb)
    Ts = T_e * (1 + 0.032 * M_e * M_e + 0.58 * (Tw / T_e - 1))
    rho_s = p_e / (R_AIR * Ts)
    mu_s = sutherland_mu(Ts)
    Re_s = rho_s * u_e * x / mu_s
    if turb:
        St = 0.0296 * Re_s ** -0.2 * PR_AIR ** (-2 / 3)
        r = PR_AIR ** (1 / 3)
        if cone:
            St *= 1.15
    else:
        St = 0.332 * Re_s ** -0.5 * PR_AIR ** (-2 / 3)
        r = PR_AIR ** 0.5
        if cone:
            St *= math.sqrt(3.0)
    h = rho_s * u_e * CP_AIR * St
    T_r = T_e * (1 + r * 0.5 * (G - 1) * M_e * M_e)
    return dict(h=h, T_r=T_r, Re_x=Re_x, turbulent=turb)


@dataclass
class HeatingStation:
    """An aerodynamic-heating location on the vehicle."""
    name: str
    kind: str = "cylinder"           # 'stagnation' | 'cone' | 'cylinder'
    x: float = 1.0                   # running length from the nose tip [m] (cone/cylinder)
    nose_radius: float = 0.005       # [m] (stagnation)
    cone_half_angle_deg: float = 10.0
    regime: str = "auto"             # 'auto' | 'laminar' | 'turbulent'
    Re_transition: float = 5e5

    def to_dict(self):
        return asdict(self)

    def heat_transfer(self, z: float, V: float, Tw: float, cone_table: ConeTable | None = None):
        """Return (h [W/m^2/K], T_r [K], info dict)."""
        atm = atmosphere(z)
        M = V / atm["a"]
        if self.kind == "stagnation":
            q, T0, coef = fay_riddell(z, V, self.nose_radius, Tw)
            return coef, T0, dict(M=M, q=q)
        if self.kind == "cone":
            if cone_table is None:
                cone_table = ConeTable(math.radians(self.cone_half_angle_deg))
            Me, pr, Tr = cone_table.edge(M)
            res = eckert_heating(atm["p"] * pr, atm["T"] * Tr, Me, self.x, Tw, self.regime,
                                 self.Re_transition, cone=True)
        else:
            res = eckert_heating(atm["p"], atm["T"], M, self.x, Tw, self.regime, self.Re_transition)
        return res["h"], res["T_r"], dict(M=M, Re_x=res["Re_x"], turbulent=res["turbulent"])
