import pandas as pd
import pytest

from sparsehydro.data.alignment import align_rainfall_flow


def test_coarse_rainfall_preserves_depth():
    clock = pd.date_range("2023-01-01", periods=6, freq="5min")
    flow = pd.DataFrame({"flow": range(6)}, index=clock)
    rain = pd.Series([.3, .6], index=clock[::3], name="rainfall_in")

    aligned = align_rainfall_flow(flow, rain)

    assert aligned.flow.tolist() == list(range(6))
    assert aligned.rainfall_in.tolist() == pytest.approx([.1] * 3 + [.2] * 3)
    assert aligned.rainfall_in.sum() == pytest.approx(rain.sum())


def test_coarse_flow_repeats_rates_including_final_interval():
    clock = pd.date_range("2023-01-01", periods=6, freq="5min", tz="America/Denver")
    flow = pd.DataFrame({"flow": [2., 3.]}, index=clock[::3])
    rain = pd.Series(range(6), index=clock, name="rainfall_in")

    aligned = align_rainfall_flow(flow, rain)

    pd.testing.assert_index_equal(aligned.index, clock.as_unit("ns").rename("datetime"))
    assert aligned.flow.tolist() == [2.] * 3 + [3.] * 3
    assert aligned.rainfall_in.tolist() == rain.tolist()


def test_offset_rainfall_is_allocated_by_overlap():
    clock = pd.date_range("2023-01-01", periods=5, freq="5min")
    flow = pd.DataFrame({"flow": range(5)}, index=clock)
    rain = pd.Series([.14, 0., .28], index=pd.date_range(clock[0], periods=3, freq="7min"))

    aligned = align_rainfall_flow(flow, rain)

    assert aligned.rainfall_in.tolist() == pytest.approx([.10, .04, .04, .20])


def test_gaps_are_reported():
    clock = pd.date_range("2023-01-01", periods=5, freq="5min")
    flow = pd.DataFrame({"flow": range(4)}, index=clock.delete(2))
    with pytest.raises(ValueError, match="regular timestamps"):
        align_rainfall_flow(flow, pd.Series(0., index=clock))
