"""Backward-compatibility shim for the old misspelled module name.

This module re-exports everything from :mod:`gtlo.sb_customizations`.
New code should import directly from ``gtlo.sb_customizations``.
"""
import warnings

warnings.warn(
    "gtlo.sb_costumizations is deprecated — use gtlo.sb_customizations instead.",
    DeprecationWarning,
    stacklevel=2,
)

from gtlo.sb_customizations import (  # noqa: F401, E402
    CnnPolicyExtendedDST,
    CnnPolicyExtendedDeepDrawing,
    GtloPolicy,
    LnMlpPolicyExtended,
    MultibatchDQN,
    gtlo_deepdrawing2rts,
    gtlo_dst,
)
