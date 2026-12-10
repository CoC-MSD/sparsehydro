"""Align flow rates and interval rainfall depths on the finest input clock."""

import numpy as np
import pandas as pd


def align_rainfall_flow(flow: pd.DataFrame, rain: pd.Series) -> pd.DataFrame:
    """Align start-labeled records on the finer input interval.

    Repeat coarser flow rates and split rainfall depths by interval overlap.

    :param flow: Flow rates with a regular datetime index.
    :type flow: pandas.DataFrame
    :param rain: Incremental rainfall depths with a regular datetime index.
    :type rain: pandas.Series
    :returns: Flow and rainfall for complete intervals within the shared coverage.
    :rtype: pandas.DataFrame
    :raises ValueError: If the inputs have invalid clocks, invalid values, or insufficient overlap.
    """
    flow, rain = flow.sort_index(), rain.sort_index()
    clocks = []
    intervals = []
    for series in (flow, rain):
        if not isinstance(series.index, pd.DatetimeIndex) or len(series) < 2:
            raise ValueError("Flow and rainfall each need at least two timestamps.")
        clock = series.index.as_unit("ns").asi8
        gaps = np.diff(clock)
        if series.index.hasnans or gaps[0] <= 0 or not (gaps == gaps[0]).all():
            raise ValueError("Flow and rainfall must have regular timestamps without gaps or duplicates.")
        clocks.append(clock)
        intervals.append(gaps[0])
    if np.isinf(flow.to_numpy(dtype=float)).any() or not np.isfinite(rain.to_numpy(dtype=float)).all():
        raise ValueError("Rainfall must be finite and flow cannot be infinite.")
    if (flow.index.tz is None) != (rain.index.tz is None):
        raise ValueError("Use consistent timezone awareness for flow and rainfall.")

    flow_clock, rain_clock = clocks
    step = min(intervals)
    origin = clocks[intervals.index(step)][0]
    start = max(flow_clock[0], rain_clock[0])
    start = origin + ((start - origin + step - 1) // step) * step
    end = min(clock[-1] + interval for clock, interval in zip(clocks, intervals))
    grid = np.arange(start, end - step + 1, step)
    if len(grid) < 2:
        raise ValueError("Flow and rainfall must overlap for at least two complete intervals.")

    aligned = flow.iloc[np.searchsorted(flow_clock, grid, side="right") - 1].copy()
    aligned.index = pd.DatetimeIndex(grid.astype("datetime64[ns]"), name="datetime")
    if flow.index.tz is not None:
        aligned.index = aligned.index.tz_localize("UTC").tz_convert(flow.index.tz)
    if intervals[1] == step and (start - rain_clock[0]) % step == 0:
        depths = rain.to_numpy()[np.searchsorted(rain_clock, grid)]
    else:
        # At most two source intervals can overlap a target interval.
        source = np.searchsorted(rain_clock, grid, side="right") - 1
        interval = intervals[1]
        first = np.minimum(step, rain_clock[source] + interval - grid)
        values = rain.to_numpy()
        depths = (values[source] * first + values[np.minimum(source + 1, len(values) - 1)]
                  * (step - first)) / interval
    aligned[rain.name or "rainfall_in"] = depths
    return aligned
