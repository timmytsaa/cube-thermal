"""Cube Thermal — CubeSat & rocket thermal-balance simulator with a built-in V&V suite.

Modules
  network      nodal thermal network solver (steady / implicit transient, radiation, heaters)
  cubesat      CubeSat orbital thermal model          orbit / environment   orbit geometry & fluxes
  rocket       rocket ascent aero-thermal model       trajectory / aeroheating / atmosphere / wall
  correlation  test-data import, correlation statistics, parameter calibration
  validation   verification & validation cases        report   HTML report generator
  plotting     presentation figures                    gui      Tkinter desktop application
"""
__version__ = "1.0.0"

from .network import ThermalNetwork, TransientResult  # noqa: F401
