"""View factors and grey-body radiative exchange.

Closed-form configuration factors from J. R. Howell, "A Catalog of Radiation Heat Transfer
Configuration Factors" (cases C-11 and C-14), and the planet-plate factor used in
D. G. Gilmore, Spacecraft Thermal Control Handbook (2002), ch. 2 / NASA TFAWS short course.
"""
from __future__ import annotations

import numpy as np

FACE_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
FACE_NORMALS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
FACE_AXIS = [0, 0, 1, 1, 2, 2]


def vf_parallel_rect(a: float, b: float, c: float) -> float:
    """Howell C-11: identical, parallel, directly opposed rectangles a x b separated by c."""
    X, Y = a / c, b / c
    t1 = 0.5 * np.log((1 + X * X) * (1 + Y * Y) / (1 + X * X + Y * Y))
    t2 = X * np.sqrt(1 + Y * Y) * np.arctan(X / np.sqrt(1 + Y * Y))
    t3 = Y * np.sqrt(1 + X * X) * np.arctan(Y / np.sqrt(1 + X * X))
    t4 = -X * np.arctan(X) - Y * np.arctan(Y)
    return float(2.0 / (np.pi * X * Y) * (t1 + t2 + t3 + t4))


def vf_perpendicular_rect(l: float, w: float, h: float) -> float:
    """Howell C-14: perpendicular rectangles sharing a common edge of length l.

    Plate 1 has width w (perpendicular to the edge), plate 2 has height h.
    Returns F(1 -> 2).
    """
    H, W = h / l, w / l
    HW2 = H * H + W * W
    s = np.sqrt(HW2)
    t = W * np.arctan(1 / W) + H * np.arctan(1 / H) - s * np.arctan(1 / s)
    lnA = np.log((1 + W * W) * (1 + H * H) / (1 + HW2))
    lnB = W * W * np.log(W * W * (1 + HW2) / ((1 + W * W) * HW2))
    lnC = H * H * np.log(H * H * (1 + HW2) / ((1 + H * H) * HW2))
    return float((t + 0.25 * (lnA + lnB + lnC)) / (np.pi * W))


def box_face_dims(L):
    """Return list of (area) for faces in FACE_NAMES order for a box with edge lengths L=(Lx,Ly,Lz)."""
    Lx, Ly, Lz = L
    a = {0: Ly * Lz, 1: Lx * Lz, 2: Lx * Ly}
    return np.array([a[FACE_AXIS[k]] for k in range(6)])


def box_view_factors(L) -> np.ndarray:
    """6x6 interior view-factor matrix of an empty rectangular box (FACE_NAMES order)."""
    L = np.asarray(L, float)
    F = np.zeros((6, 6))
    for i in range(6):
        p = FACE_AXIS[i]
        for j in range(6):
            q = FACE_AXIS[j]
            if i == j:
                continue
            if p == q:   # opposite faces
                o = [k for k in range(3) if k != p]
                F[i, j] = vf_parallel_rect(L[o[0]], L[o[1]], L[p])
            else:        # adjacent faces sharing an edge along axis r
                r = 3 - p - q
                F[i, j] = vf_perpendicular_rect(L[r], L[q], L[p])
    return F


def plate_earth_vf(theta, H):
    """View factor from a one-sided flat plate to a sphere (planet).

    theta : angle between plate outward normal and the nadir direction [rad] (0 = facing planet)
    H     : r / R_planet (distance from planet centre over planet radius), > 1
    """
    theta = np.asarray(theta, float)
    H = np.asarray(H, float)
    th, H = np.broadcast_arrays(theta, H)
    F = np.zeros(th.shape)
    rho = np.arcsin(1.0 / H)
    full = th <= np.pi / 2 - rho
    part = (~full) & (th < np.pi / 2 + rho)
    F[full] = np.cos(th[full]) / H[full] ** 2
    if np.any(part):
        t = th[part]
        h = H[part]
        x = np.sqrt(h * h - 1)
        st, ct = np.sin(t), np.cos(t)
        a1 = np.arcsin(np.clip(x / (h * st), -1, 1))
        a2 = np.arccos(np.clip(-x * ct / st, -1, 1))
        sq = np.sqrt(np.clip(1 - (h * ct) ** 2, 0, None))
        F[part] = 0.5 - a1 / np.pi + (ct * a2 - x * sq) / (np.pi * h * h)
    return F if F.ndim else float(F)


def sphere_earth_vf(H):
    """View factor from a small sphere (or orientation-averaged plate) to the planet."""
    H = np.asarray(H, float)
    return 0.5 * (1 - np.sqrt(1 - 1 / H ** 2))


def grey_enclosure_exchange(A, eps, F) -> np.ndarray:
    """Radiative exchange factors (script-F * A) for a closed grey-diffuse enclosure.

    Radiosity method: q = A (I - F) (I - rho F)^-1 eps * E_b.
    Returns symmetric matrix Rx [m^2] with net flow i<-j = sigma * Rx_ij (T_j^4 - T_i^4).
    Rows of F must sum to 1 (closed enclosure).
    """
    A = np.asarray(A, float)
    eps = np.asarray(eps, float)
    F = np.asarray(F, float)
    n = len(A)
    rho = 1.0 - eps
    M = (A[:, None] * (np.eye(n) - F)) @ np.linalg.solve(np.eye(n) - rho[:, None] * F, np.diag(eps))
    Rx = -M
    np.fill_diagonal(Rx, 0.0)
    Rx = 0.5 * (Rx + Rx.T)  # remove round-off asymmetry
    return Rx


def monte_carlo_rect_vf(p1, u1, v1, p2, u2, v2, n=200000, seed=1) -> float:
    """Independent Monte-Carlo check of the view factor between two rectangles.

    Rectangle k spans p_k + s*u_k + t*v_k, s,t in [0,1]; normal of plate 1 = u1 x v1
    (must point toward plate 2).
    """
    rng = np.random.default_rng(seed)
    p1, u1, v1, p2, u2, v2 = (np.asarray(a, float) for a in (p1, u1, v1, p2, u2, v2))
    n1 = np.cross(u1, v1)
    n1 /= np.linalg.norm(n1)
    # orthonormal tangent basis for plate 1
    t1 = u1 / np.linalg.norm(u1)
    t2 = np.cross(n1, t1)
    s, t = rng.random(n), rng.random(n)
    origin = p1 + s[:, None] * u1 + t[:, None] * v1
    # cosine-weighted hemisphere directions
    r1, r2 = rng.random(n), rng.random(n)
    phi = 2 * np.pi * r1
    sin_t = np.sqrt(r2)
    cos_t = np.sqrt(1 - r2)
    d = (np.cos(phi) * sin_t)[:, None] * t1 + (np.sin(phi) * sin_t)[:, None] * t2 + cos_t[:, None] * n1
    n2 = np.cross(u2, v2)
    denom = d @ n2
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = ((p2 - origin) @ n2) / denom
    hitp = origin + lam[:, None] * d
    rel = hitp - p2
    a = rel @ u2 / (u2 @ u2)
    b = rel @ v2 / (v2 @ v2)
    hit = (lam > 1e-12) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
    return float(hit.mean())
