"""sparsehydro.models.abstraction — rainfall-abstraction (tank) models.

Ported from the Parsimonious Functions ``tank_models.py``.  Each model tracks a
storage "tank" whose fill state modulates a state-dependent effective-area
multiplier applied to rainfall, producing an *effective rainfall* series that
can be convolved with a unit hydrograph.

Models
------
- :class:`ConstantDrainTank` — ``V_C``: constant drainage per step.
- :class:`LinearDrainTank` — ``V_lin``: drainage proportional to storage (``k·V``).
- :class:`SqrtDrainTank` — ``V_sroot``: drainage proportional to ``k·sqrt(V)``.
- :class:`ExternalExcess` — no parameters; excess read from data or supplied
  by another model inside a composite.
- :class:`WetnessIndex` — forcing-only antecedent wetness that scales slow
  RDII pathways (stores no water).
- :class:`WetnessGWI` — water routed through a wetness-gated groundwater
  infiltration unit hydrograph.

These models expose the :class:`~sparsehydro.models.IModel` lifecycle. The
abstraction stores emit a ``p_excess_in`` / ``p_excess_mm`` column, matching
:class:`~sparsehydro.models.rdii.IAModel` so they are interchangeable as the
abstraction stage of :class:`~sparsehydro.models.AbstractionUHModel`.
"""

from .external import ExternalExcess
from .soil_groundwater import SoilGroundwaterStore
from .tank import (
    ConstantDrainTank,
    LinearDrainTank,
    SqrtDrainTank,
    TankAbstractionModel,
)
from .wetness import WetnessIndex
from .wetness_gwi import WetnessGWI, WetnessGWIConfig

__all__ = [
    "ExternalExcess",
    "SoilGroundwaterStore",
    "WetnessIndex",
    "WetnessGWI",
    "WetnessGWIConfig",
    "TankAbstractionModel",
    "ConstantDrainTank",
    "LinearDrainTank",
    "SqrtDrainTank",
]
