"""Flow-rate and rainfall-depth conversions used by RDII reports."""

CFS_SECONDS_TO_MG = (1728.0 / 231.0) / 1_000_000.0
CFS_TO_FLOW = {
    "cfs": 1.0,
    "mgd": CFS_SECONDS_TO_MG * 86400,
    "cms": 0.3048**3,
    "lps": 0.3048**3 * 1000,
}
INCHES_TO_RAIN = {"in": 1.0, "mm": 25.4}
