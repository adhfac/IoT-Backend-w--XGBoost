import math
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

TARGET_COLUMNS = [
    "temperatureC",
    "humidityPct",
    "illuminanceLux",
    "soundAvgP2P",
    "estimatedNoiseDba",
]

SHORT_HORIZONS = [30, 60, 120]

SHORT_TERM_FEATURE_NAMES = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "temperatureC_last", "temperatureC_mean15", "temperatureC_mean60", "temperatureC_delta30",
    "humidityPct_last", "humidityPct_mean15", "humidityPct_mean60", "humidityPct_delta30",
    "illuminanceLux_last", "illuminanceLux_mean15", "illuminanceLux_mean60", "illuminanceLux_delta30",
    "soundAvgP2P_last", "soundAvgP2P_mean15", "soundAvgP2P_mean60", "soundAvgP2P_delta30",
    "estimatedNoiseDba_last", "estimatedNoiseDba_mean15", "estimatedNoiseDba_mean60", "estimatedNoiseDba_delta30",
]

DAILY_SLOT_FEATURE_NAMES = [
    "target_hour_sin", "target_hour_cos", "target_dow_sin", "target_dow_cos",
    "lead_hours",
    "anchor_temperatureC", "anchor_humidityPct", "anchor_illuminanceLux",
    "anchor_soundAvgP2P", "anchor_estimatedNoiseDba",
]


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _cyclical_time(dt_utc: datetime, tz_name: str = "Asia/Jakarta") -> tuple[float, float, float, float]:
    local_dt = _to_utc(dt_utc).astimezone(ZoneInfo(tz_name))
    hour_frac = local_dt.hour + (local_dt.minute / 60.0)
    hour_rad = 2.0 * math.pi * (hour_frac / 24.0)
    dow_rad = 2.0 * math.pi * (local_dt.weekday() / 7.0)
    return math.sin(hour_rad), math.cos(hour_rad), math.sin(dow_rad), math.cos(dow_rad)


def _safe_float(val) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return float("nan")
    return float(val)


def build_short_term_features_from_readings(
    readings: list[dict],
    cutoff_utc: datetime,
    tz_name: str = "Asia/Jakarta",
) -> pd.DataFrame:
    """Membentuk 1 baris fitur inferensi dari riwayat 60 menit terakhir (tanpa menghapus NaN)."""
    cutoff = _to_utc(cutoff_utc)
    sorted_rows = sorted(readings, key=lambda r: _to_utc(r["measuredAt"]))

    h_sin, h_cos, d_sin, d_cos = _cyclical_time(cutoff, tz_name)
    feat: dict[str, float] = {
        "hour_sin": h_sin,
        "hour_cos": h_cos,
        "dow_sin": d_sin,
        "dow_cos": d_cos,
    }

    t15 = cutoff - timedelta(minutes=15)
    t30 = cutoff - timedelta(minutes=30)
    t60 = cutoff - timedelta(minutes=60)

    for col in TARGET_COLUMNS:
        vals_all = [(_to_utc(r["measuredAt"]), _safe_float(r.get(col))) for r in sorted_rows]
        valid_all = [(t, v) for t, v in vals_all if not math.isnan(v) and t <= cutoff]

        last_val = valid_all[-1][1] if valid_all else float("nan")
        vals_15 = [v for t, v in valid_all if t >= t15]
        vals_60 = [v for t, v in valid_all if t >= t60]
        vals_before_30 = [v for t, v in valid_all if t <= t30]

        mean15 = float(np.mean(vals_15)) if vals_15 else float("nan")
        mean60 = float(np.mean(vals_60)) if vals_60 else float("nan")
        delta30 = (last_val - vals_before_30[-1]) if (not math.isnan(last_val) and vals_before_30) else float("nan")

        feat[f"{col}_last"] = last_val
        feat[f"{col}_mean15"] = mean15
        feat[f"{col}_mean60"] = mean60
        feat[f"{col}_delta30"] = delta30

    return pd.DataFrame([feat], columns=SHORT_TERM_FEATURE_NAMES)


def build_daily_slot_features(
    target_utc: datetime,
    cutoff_utc: datetime,
    latest_values: dict[str, float | None],
    tz_name: str = "Asia/Jakarta",
) -> pd.DataFrame:
    """Membentuk 1 baris fitur untuk proyeksi slot waktu sisa hari ini."""
    h_sin, h_cos, d_sin, d_cos = _cyclical_time(target_utc, tz_name)
    lead_hours = max(0.0, (_to_utc(target_utc) - _to_utc(cutoff_utc)).total_seconds() / 3600.0)
    feat = {
        "target_hour_sin": h_sin,
        "target_hour_cos": h_cos,
        "target_dow_sin": d_sin,
        "target_dow_cos": d_cos,
        "lead_hours": lead_hours,
        "anchor_temperatureC": _safe_float(latest_values.get("temperatureC")),
        "anchor_humidityPct": _safe_float(latest_values.get("humidityPct")),
        "anchor_illuminanceLux": _safe_float(latest_values.get("illuminanceLux")),
        "anchor_soundAvgP2P": _safe_float(latest_values.get("soundAvgP2P")),
        "anchor_estimatedNoiseDba": _safe_float(latest_values.get("estimatedNoiseDba")),
    }
    return pd.DataFrame([feat], columns=DAILY_SLOT_FEATURE_NAMES)