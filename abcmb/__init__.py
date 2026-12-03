"""
ABCMB.

A fully differentiable Boltzmann solver for the CMB.
"""

__author__ = 'Zilu Zhou, Cara Giovanetti, and Hongwan Liu'

from importlib.util import find_spec

if find_spec("hyrex") is None or find_spec("linx") is None:
    raise ImportError("ABCMB requires HyRex and LINX: pip install hyrexy linx-bbn")