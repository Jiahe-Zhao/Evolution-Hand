"""Opt-in AX50 hand prototype stages (2026-12-05).

Nothing in this package changes the baseline ``ax50_rigid`` runtime or the
baseline asset package. Import it explicitly::

    from ax50_hand_vnext import PrototypeHand

Stage flags default to the baseline behaviour:

* ``coordination='independent'``  (Stage 1 opt-in: ``'pip_dip'``)
* ``mcp_lateral=False``           (Stage 2 opt-in)
* ``finger_radius_scale=1.0``     (Stage 3 opt-in)
"""
from portable_runtime import bootstrap

bootstrap()

from .prototype import PrototypeHand, PrototypeVisualSkin

__all__ = ["PrototypeHand", "PrototypeVisualSkin"]
