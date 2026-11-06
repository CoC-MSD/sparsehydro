"""Whole-storm grouping and fixed event holdouts."""

import numpy as np
import pandas as pd


def storm_tail_mask(timestamps, events, *, tail_hours=24, split="fit"):
    """Select whole storm envelopes plus tails, stopping before the next storm.

    Group/split events first. Original event IDs and holdout windows are unchanged;
    tails never cross into another storm, regardless of its split. Missing data
    and the end of the supplied timeline naturally truncate selection.
    """
    if not np.isfinite(tail_hours) or tail_hours < 0:
        raise ValueError("tail_hours must be finite and nonnegative")
    storms = events.groupby("storm_id").agg(start=("start", "min"), end=("end", "max"),
                                           split=("split", "first"))
    if events.groupby("storm_id").split.nunique().ne(1).any():
        raise ValueError("Each storm must belong to one split")
    storms = storms.sort_values("start")
    times = pd.DatetimeIndex(timestamps)
    mask = np.zeros(len(times), dtype=bool)
    for row, next_start in zip(storms.itertuples(), storms.start.shift(-1)):
        if row.split == split:
            end = row.end + pd.Timedelta(hours=tail_hours)
            mask |= (times >= row.start) & (times <= end) & (True if pd.isna(next_start) else times < next_start)
    return mask


def group_storm_events(events, *, gap_hours=24, validation_events=None, seed=20261102):
    """Group nearby event windows and optionally reserve an exact event count.

    Input columns are ``event_id``, ``start`` and ``end`` (or ``*_datetime``
    from ``events_to_dataframe``). A new storm starts
    only after the running previous end plus ``gap_hours``. The gap is a
    declared grouping assumption, not proof that storm residuals are independent.
    Returns the chronological table with ``storm_id``. If ``validation_events``
    is supplied, ``split`` assigns whole groups to fixed fit/validation roles.
    The count refers to original event IDs, not groups. A seeded subset-sum
    selection achieves that exact count without splitting a storm group.

    :param events: Event table to group, summarize or plot.
    :type events: pandas.DataFrame
    :param gap_hours: Minimum dry separation in hours before starting a new storm group.
    :type gap_hours: float
    :param validation_events: Optional exact number of event IDs to reserve as whole storm groups.
    :type validation_events: int or None
    :param seed: Random seed for reproducible initialization.
    :type seed: int or None
    :returns: Chronological events with storm_id and optional fit/validation split.
    :rtype: pandas.DataFrame
    """
    df = events.copy()
    for name in ["start", "end"]:
        if name not in df:
            df[name] = df[f"{name}_datetime"]
    df = df.sort_values("start").reset_index(drop=True)
    if not len(df) or df.event_id.duplicated().any() or df.event_id.isna().any():
        raise ValueError("Supply nonempty, uniquely identified events")
    df[["start", "end"]] = df[["start", "end"]].apply(pd.to_datetime)
    df = df.sort_values("start").reset_index(drop=True)
    if df[["start", "end"]].isna().any().any() or (df.end < df.start).any():
        raise ValueError("Event timestamps must be valid with end >= start")
    if not np.isfinite(gap_hours) or gap_hours < 0:
        raise ValueError("gap_hours must be finite and nonnegative")
    previous_end = df.end.cummax().shift()
    df["storm_id"] = (previous_end.isna() | (df.start > previous_end + pd.Timedelta(hours=gap_hours))).cumsum()
    if validation_events is not None:
        if not isinstance(validation_events, int) or not 0 < validation_events < len(df):
            raise ValueError("validation_events must be between one and event count minus one")
        sizes, choices = df.groupby("storm_id").size(), {0: []}
        for group in np.random.default_rng(seed).permutation(sizes.index):
            for count, selected in list(choices.items()):
                total = count + int(sizes[group])
                if total <= validation_events and total not in choices:
                    choices[total] = selected + [int(group)]
            if validation_events in choices:
                break
        if validation_events not in choices:
            raise ValueError("Cannot reserve that exact event count without splitting a storm group")
        df["split"] = np.where(df.storm_id.isin(choices[validation_events]), "validation", "fit")
    return df
