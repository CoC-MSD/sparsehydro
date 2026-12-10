"""Defaults shared by the end-to-end SWMM RTK notebook and benchmark."""

DRY_WEATHER = dict(pattern="auto", smooth_window=48, smooth_polyorder=2,
                   missing_value=-999.0, fill_missing_with_baseflow=True)
MIN_EVENT_RAIN_IN = 0.01


def detector_settings(step_minutes):
    """Convert the default detector's time windows into calibration samples.

    :param step_minutes: Calibration timestep in minutes.
    :type step_minutes: float
    :returns: Keyword arguments for the event detector.
    :rtype: dict
    """
    return dict(
        height_perc=40, prom_perc=90, width_perc=25,
        distance=max(1, round(60 / step_minutes)),
        window_length=max(5, round(120 / step_minutes)),
        polyorder=3, deriv_factor=1.5, sg_0_per=.5, sg_1_per=.15, sg_2_per=1.,
        window_size=max(1, round(360 / step_minutes)), simp_th=.75, back_to_back=True,
    )
