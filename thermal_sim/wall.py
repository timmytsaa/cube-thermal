"""1-D multilayer wall discretisation (finite volume) as thermal-network nodes.

Each layer is split into n cells (node at cell centre).  An arithmetic (massless) node is
placed on the outer and inner surfaces so that surface temperature and surface heat fluxes
(aero heating, radiation) are represented exactly at the surface.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List

import numpy as np

from .materials import MATERIALS
from .network import ThermalNetwork


@dataclass
class Layer:
    material: str
    thickness: float      # [m]
    n_cells: int = 6

    def to_dict(self):
        return asdict(self)


def add_wall(net: ThermalNetwork, prefix: str, layers: List[Layer], area: float, T0: float,
             contact_conductance: float | None = None):
    """Add a 1-D wall to the network.  Returns (outer_surface_node, inner_surface_node, cell_names, x_centres).

    contact_conductance : optional interface conductance between layers [W/m^2/K]
    """
    cells = []
    xs = []
    x0 = 0.0
    prev = None   # (name, half-cell resistance)
    out_name = f"{prefix}.surf_out"
    in_name = f"{prefix}.surf_in"
    net.add_node(out_name, 0.0, T0)
    for li, L in enumerate(layers):
        m = MATERIALS[L.material]
        dx = L.thickness / L.n_cells
        for c in range(L.n_cells):
            name = f"{prefix}.L{li}.c{c}"
            vol = dx * area
            C_of_T = (lambda T, _m=m, _v=vol: _m.rho * _m.cp_at(T) * _v) if m.cp_table else None
            net.add_node(name, m.rho * m.cp_at(T0) * vol, T0, C_of_T=C_of_T)
            r_half = dx / (2 * m.k * area)
            if prev is None:
                net.add_conductor(out_name, name, 1.0 / r_half)
            else:
                r = prev[1] + r_half
                if c == 0 and contact_conductance:
                    r += 1.0 / (contact_conductance * area)
                net.add_conductor(prev[0], name, 1.0 / r)
            prev = (name, r_half)
            cells.append(name)
            xs.append(x0 + (c + 0.5) * dx)
        x0 += L.thickness
    net.add_node(in_name, 0.0, T0)
    net.add_conductor(prev[0], in_name, 1.0 / prev[1])
    return out_name, in_name, cells, np.array(xs)
