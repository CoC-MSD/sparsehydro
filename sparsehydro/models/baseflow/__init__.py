"""Baseline (sanitary / dry-weather) flow: shapes, pre-fit estimators, components."""

from ._shapes import CenteredWeeklyPattern, ObservedBackground, SanitaryTemplate, validate_background_options
from .components import CenteredWeeklyPatternModel, ObservedBackgroundModel, SanitaryTemplateModel, sanitary_baseline_model
from .fourier import (
    FourierSeasonalPattern, FourierSeasonalityModel, Seasonality, fit_fourier_seasonalities, resolve_seasonalities,
)
from .fitting import (
    PatternEstimate,
    estimate_fourier_sanitary_shapes,
    estimate_observed_background,
    estimate_sanitary_level,
    estimate_sanitary_shapes,
    estimate_sanitary_template,
    profile_slot_levels,
    slot_of_week,
)

__all__ = [
    "SanitaryTemplate",
    "CenteredWeeklyPattern",
    "FourierSeasonalPattern",
    "Seasonality",
    "ObservedBackground",
    "validate_background_options",
    "SanitaryTemplateModel",
    "CenteredWeeklyPatternModel",
    "FourierSeasonalityModel",
    "ObservedBackgroundModel",
    "sanitary_baseline_model",
    "PatternEstimate",
    "estimate_fourier_sanitary_shapes",
    "estimate_observed_background",
    "estimate_sanitary_level",
    "estimate_sanitary_shapes",
    "estimate_sanitary_template",
    "fit_fourier_seasonalities",
    "profile_slot_levels",
    "resolve_seasonalities",
    "slot_of_week",
]
