"""Report styling for Plotly figures."""

import re

import plotly.graph_objects as go


def report_figure(figure: go.Figure, *, one_to_one: bool = False) -> go.Figure:
    """Copy a figure with labels and spacing sized for a report.

    :param figure: Interactive figure to style.
    :param one_to_one: Place event agreement statistics above the panels.
    :returns: Report figure with the original traces and axis ranges.
    """
    report = go.Figure(figure)
    margin = figure.layout.margin
    top, bottom = max(margin.t or 0, 110), max(margin.b or 0, 150)
    height = max(figure.layout.height or 700, 720, top + bottom + 370)
    if one_to_one:
        height = max(height, 1380)
    report.update_layout(
        width=1080, height=height, autosize=False,
        font={"family": "Arial, sans-serif", "size": 20},
        title_font_size=27,
        legend={"font": {"size": 17}, "orientation": "h",
                "x": 0.5, "xanchor": "center", "y": (10 - bottom) / (height - top - bottom),
                "yanchor": "bottom"},
        margin={"l": max(margin.l or 0, 92), "r": max(margin.r or 0, 52), "t": top, "b": bottom},
    )
    report.update_xaxes(tickfont_size=19, title_font_size=23, automargin=True,
                        rangeslider_visible=False, tickangle=0, nticks=7)
    report.update_yaxes(tickfont_size=19, title_font_size=23, automargin=True)
    panel_titles = {note.text for note in report.layout.annotations
                    if note.xref == note.yref == "paper" and note.showarrow is False}
    for axis in report.select_yaxes():
        if axis.title.text in panel_titles:
            axis.title.text = None
        elif axis.domain and axis.domain[1] - axis.domain[0] < 0.33:
            axis.title.font.size = 17
    event_labels = [note for note in report.layout.annotations
                    if re.fullmatch(r"E\d+", note.text or "")]
    for note in report.layout.annotations:
        note.font.size = max(note.font.size or 0, 18)
    if len(event_labels) > 24:
        for note in event_labels:
            note.visible = False
    if one_to_one:
        _style_event_agreement(report)
    report.layout.updatemenus = ()
    report.layout.sliders = ()
    return report

def _style_event_agreement(figure: go.Figure) -> None:
    """Apply the report panel layout to the existing event comparisons."""
    figure.update_layout(paper_bgcolor="white", plot_bgcolor="#f7f8fb",
                         title_font_color="#003478")
    figure.update_xaxes(gridcolor="#d4dce5", linecolor="#b4bfcb")
    figure.update_yaxes(gridcolor="#d4dce5", linecolor="#b4bfcb")
    for trace in figure.data:
        if trace.type != "scatter":
            continue
        if trace.mode == "lines":
            trace.line.update(color="#5d6570", dash="dash")
        elif trace.mode == "markers":
            name = trace.name or ""
            validation = "Validation" in name
            color = "#be3435" if validation else "#3b77b0" if "other" in name else "#167e78"
            trace.marker.update(color=color, symbol="star" if validation else "diamond",
                                opacity=0.88, line_width=0)
    titles = [note for note in figure.layout.annotations if note.xref == note.yref == "paper"]
    stats = [note for note in figure.layout.annotations if str(note.xref).endswith(" domain")]
    for title, stat in zip(titles, stats):
        xaxis = figure.layout[stat.xref.split()[0].replace("x", "xaxis")]
        yaxis = figure.layout[stat.yref.split()[0].replace("y", "yaxis")]
        left, top = xaxis.domain[0], yaxis.domain[1]
        yaxis.domain = (yaxis.domain[0], top - 0.095)
        title.update(x=left, y=top + 0.008, xanchor="left", yanchor="bottom",
                     font_size=22, text=f"<b>{title.text}</b>")
        stat.update(xref="paper", yref="paper", x=left, y=top, xanchor="left",
                    yanchor="top", bgcolor="white", font_size=18)
