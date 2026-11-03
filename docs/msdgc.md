# MSDGC event agreement plots

`sparsehydro.visualization` exposes `msdgc_event_diagnostics`,
`summarize_msdgc_events`, and `plot_msdgc_events`. These port the supplied
`rtk_experiments/msdgc_event_plots.py` calculations and Plotly panels into the
library, without its command-line/export machinery.

```python
from sparsehydro.visualization import msdgc_event_diagnostics, plot_msdgc_events

# Columns: datetime, event_id, observed_cfs, and one model-flow column, all CFS.
events = msdgc_event_diagnostics(predictions, "model", validation_event_ids=(49, 128),
                               step_minutes=5, sample_kind="interval-start", flow_basis="rdii")
fig = plot_msdgc_events(events, "model")
```

For event duration D in minutes, the window durations are conveyance
`min(30, max(15, D/24))`, overflow/storage `min(240, max(20, D/4))`, and treatment
`max(30, .75*D)`. Observed and modeled moving maxima are computed independently,
with exact fractional-interval integration under the declared sampling convention.
Their windows can differ; these volumes do not measure timing agreement.

The four panels show peak CFS and three maximum window volumes in million US
gallons. Calibration and validation are distinct; axes have equal scales and
include the 1:1 line. Summaries include CCC, origin-constrained slope, correlation,
and bias. No compliance thresholds are invented.

Five-minute or finer input is the default. `allow_coarse=True` explicitly permits
native-resolution diagnostics (with a warning), never upsampling. A 15-minute RDII
plot is not a five-minute total-flow compliance assessment. Set the flow basis
and interval convention deliberately. `on_invalid="flag"` preserves invalid event
rows and QC reasons; short windows are not stretched or silently dropped.
