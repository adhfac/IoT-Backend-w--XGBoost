import math
import os
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import joblib
from google.cloud import firestore
from google.cloud.firestore import Client

from app.core.config import settings
from app.services.feature_service import (
    SHORT_HORIZONS,
    TARGET_COLUMNS,
    build_daily_slot_features,
    build_short_term_features_from_readings,
)
from app.services.scoring_service import (
    evaluate_prediction_suitability,
    group_best_windows,
)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _clamp_prediction(col: str, val: float) -> float:
    if col == "temperatureC":
        return round(max(10.0, min(55.0, val)), 2)
    if col == "humidityPct":
        return round(max(0.0, min(100.0, val)), 2)
    if col == "illuminanceLux":
        return round(max(0.0, min(100000.0, val)), 1)
    if col == "soundAvgP2P":
        return round(max(0.0, min(4095.0, val)), 2)
    if col == "estimatedNoiseDba":
        return round(max(20.0, min(110.0, val)), 2)
    return round(val, 2)


@lru_cache(maxsize=16)
def _load_model_bundle(artifact_path: str, mtime: float) -> dict[str, Any]:
    return joblib.load(artifact_path)


def get_room_xgb_bundle(room_id: str) -> dict[str, Any] | None:
    artifact_path = os.path.join(settings.MODEL_DIR, f"{room_id}_xgb.joblib")
    if not os.path.exists(artifact_path):
        return None
    return _load_model_bundle(artifact_path, os.path.getmtime(artifact_path))


def _load_hourly_profile(room_ref, tz_name: str) -> dict[int, dict[str, float]]:
    """Membaca ringkasan per jam terbaru untuk baseline proyeksi per jam."""
    snaps = (
        room_ref.collection("hourlySummaries")
        .order_by("hourStartAt", direction=firestore.Query.DESCENDING)
        .limit(168)  # maks 7 hari terakhir
        .stream()
    )
    buckets: dict[int, dict[str, list[float]]] = {}
    tz = ZoneInfo(tz_name)
    mapping = {
        "temperatureC": "avgTempC",
        "humidityPct": "avgHumidityPct",
        "illuminanceLux": "avgLux",
        "soundAvgP2P": "avgSoundP2P",
        "estimatedNoiseDba": "avgNoiseDba",
    }

    for doc in snaps:
        d = doc.to_dict() or {}
        h_start = d.get("hourStartAt")
        if not h_start:
            continue
        local_hour = _to_utc(h_start).astimezone(tz).hour
        buckets.setdefault(local_hour, {k: [] for k in TARGET_COLUMNS})
        for target_k, src_k in mapping.items():
            v = d.get(src_k)
            if v is not None:
                buckets[local_hour][target_k].append(float(v))

    profile: dict[int, dict[str, float]] = {}
    for hour, cols in buckets.items():
        profile[hour] = {
            k: round(sum(vals) / len(vals), 2)
            for k, vals in cols.items()
            if vals
        }
    return profile


def _generate_today_slots(now_utc: datetime, tz_name: str, start_hour: int, end_hour: int) -> list[datetime]:
    """Membuat daftar slot per 30 menit dari sisa jam belajar hari ini."""
    tz = ZoneInfo(tz_name)
    now_local = now_utc.astimezone(tz)

    # Bulatkan ke kelipatan 30 menit berikutnya
    minute_block = 30 if now_local.minute < 30 else 60
    first_slot = now_local.replace(minute=0, second=0, microsecond=0) + timedelta(minutes=minute_block)

    day_start = now_local.replace(hour=start_hour, minute=0, second=0, microsecond=0)
    day_end = now_local.replace(hour=end_hour, minute=0, second=0, microsecond=0)

    cursor = max(first_slot, day_start)
    slots: list[datetime] = []
    while cursor < day_end:
        slots.append(cursor.astimezone(timezone.utc))
        cursor += timedelta(minutes=30)
    return slots


def run_forecast_for_room(db: Client, room_id: str, room_data: dict[str, Any]) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    room_ref = db.collection("rooms").document(room_id)
    latest_ref = room_ref.collection("state").document("latest")

    tz_name = room_data.get("timezone", "Asia/Jakarta")
    vent_type = room_data.get("ventilationType", "natural")
    threshold_cfg = room_data.get("thresholdConfig") or {}
    study_start_hour = int(threshold_cfg.get("studyStartHour", 7))
    study_end_hour = int(threshold_cfg.get("studyEndHour", 22))

    # 1. Ambil 24 pengukuran terakhir (~2 jam untuk fitur lag 60 menit)
    recent_snaps = list(
        room_ref.collection("readings")
        .order_by("measuredAt", direction=firestore.Query.DESCENDING)
        .limit(24)
        .stream()
    )
    recent_readings = [doc.to_dict() for doc in recent_snaps if (doc.to_dict() or {}).get("timeSynced", True)]

    if not recent_readings:
        latest_ref.set({"forecastStatus": "insufficient_history"}, merge=True)
        return {"roomId": room_id, "status": "insufficient_history"}

    cutoff_utc = _to_utc(recent_readings[0]["measuredAt"])
    age_minutes = (now_utc - cutoff_utc).total_seconds() / 60.0

    # Hentikan prediksi baru bila data usang > 15 menit
    if age_minutes > settings.STALE_DATA_MINUTES:
        latest_ref.set({"forecastStatus": "stale_data"}, merge=True)
        return {"roomId": room_id, "status": "stale_data", "ageMinutes": round(age_minutes, 1)}

    # Nilai valid terakhir tiap parameter (sebagai anchor & persistence fallback)
    latest_values: dict[str, float | None] = {}
    for col in TARGET_COLUMNS:
        found = next((r.get(col) for r in recent_readings if r.get(col) is not None), None)
        latest_values[col] = float(found) if found is not None else None

    bundle = get_room_xgb_bundle(room_id)
    hourly_profile = _load_hourly_profile(room_ref, tz_name)

    if bundle is not None:
        model_id = bundle.get("modelId", f"xgb_{room_id}")
        forecast_mode = "ready"
        X_short = build_short_term_features_from_readings(recent_readings, cutoff_utc, tz_name)
    else:
        model_id = "baseline_persistence_v1"
        forecast_mode = "baseline_only"
        X_short = None

    # 2. Hitung prediksi jangka pendek (30, 60, 120 menit)
    targets_map: dict[str, Any] = {}
    short_preds_by_horizon: dict[int, dict[str, float | None]] = {}

    for h in SHORT_HORIZONS:
        target_at = cutoff_utc + timedelta(minutes=h)
        target_local_hour = target_at.astimezone(ZoneInfo(tz_name)).hour
        preds: dict[str, float | None] = {}

        for col in TARGET_COLUMNS:
            if bundle is not None and X_short is not None:
                model = bundle.get("short_models", {}).get(h, {}).get(col)
                if model is not None:
                    raw_pred = float(model.predict(X_short)[0])
                    preds[col] = _clamp_prediction(col, raw_pred)
                else:
                    preds[col] = latest_values.get(col)
            else:
                # Baseline: gabungkan nilai terakhir dengan rata-rata historis jam target jika ada
                hist_val = hourly_profile.get(target_local_hour, {}).get(col)
                last_val = latest_values.get(col)
                if hist_val is not None and last_val is not None:
                    preds[col] = _clamp_prediction(col, 0.6 * last_val + 0.4 * hist_val)
                else:
                    preds[col] = last_val if last_val is not None else hist_val

        score, is_rec, _ = evaluate_prediction_suitability(
            temperature_c=preds["temperatureC"],
            humidity_pct=preds["humidityPct"],
            illuminance_lux=preds["illuminanceLux"],
            noise_dba=preds["estimatedNoiseDba"],
            ventilation_type=vent_type,
        )
        short_preds_by_horizon[h] = preds
        targets_map[f"m{h}"] = {
            "targetAt": target_at,
            "temperatureC": preds["temperatureC"],
            "humidityPct": preds["humidityPct"],
            "illuminanceLux": preds["illuminanceLux"],
            "soundP2P": preds["soundAvgP2P"],
            "estimatedNoiseDba": preds["estimatedNoiseDba"],
            "suitabilityScore": score,
            "isRecommended": is_rec,
        }

    # Simpan dokumen forecasts/{forecastId}
    forecast_id = f"fc_{now_utc.strftime('%Y%m%dT%H%M%SZ')}"
    room_ref.collection("forecasts").document(forecast_id).set({
        "generatedAt": now_utc,
        "inputCutoffAt": cutoff_utc,
        "modelId": model_id,
        "status": forecast_mode,
        "targets": targets_map,
    })

    # 3. Proyeksi slot per 30 menit untuk sisa hari berjalan -> recommendations/{YYYY-MM-DD}
    slots_utc = _generate_today_slots(now_utc, tz_name, study_start_hour, study_end_hour)
    hourly_slots: list[dict[str, Any]] = []
    tz = ZoneInfo(tz_name)

    for slot_utc in slots_utc:
        lead_min = (slot_utc - cutoff_utc).total_seconds() / 60.0
        slot_local = slot_utc.astimezone(tz)

        if lead_min <= 45:
            slot_preds = short_preds_by_horizon[30]
        elif lead_min <= 90:
            slot_preds = short_preds_by_horizon[60]
        elif lead_min <= 135:
            slot_preds = short_preds_by_horizon[120]
        else:
            slot_preds = {}
            if bundle is not None and bundle.get("daily_models"):
                X_slot = build_daily_slot_features(slot_utc, cutoff_utc, latest_values, tz_name)
                for col in TARGET_COLUMNS:
                    d_model = bundle["daily_models"].get(col)
                    if d_model is not None:
                        slot_preds[col] = _clamp_prediction(col, float(d_model.predict(X_slot)[0]))
                    else:
                        slot_preds[col] = latest_values.get(col)
            else:
                hist_hour = hourly_profile.get(slot_local.hour, {})
                for col in TARGET_COLUMNS:
                    slot_preds[col] = hist_hour.get(col, latest_values.get(col))

        score, is_rec, reason = evaluate_prediction_suitability(
            temperature_c=slot_preds["temperatureC"],
            humidity_pct=slot_preds["humidityPct"],
            illuminance_lux=slot_preds["illuminanceLux"],
            noise_dba=slot_preds["estimatedNoiseDba"],
            ventilation_type=vent_type,
        )
        hourly_slots.append({
            "slotAt": slot_utc,
            "localLabel": slot_local.strftime("%H:%M"),
            "temperatureC": slot_preds["temperatureC"],
            "humidityPct": slot_preds["humidityPct"],
            "illuminanceLux": slot_preds["illuminanceLux"],
            "estimatedNoiseDba": slot_preds["estimatedNoiseDba"],
            "suitabilityScore": score,
            "isRecommended": is_rec,
            "reason": reason,
        })

    best_windows, has_ideal = group_best_windows(hourly_slots, ventilation_type=vent_type)
    date_id = now_utc.astimezone(tz).strftime("%Y-%m-%d")
    room_name = room_data.get("name", room_id)

    if best_windows:
        top = best_windows[0]
        start_str = top["startAt"].astimezone(tz).strftime("%H:%M")
        end_str = top["endAt"].astimezone(tz).strftime("%H:%M")
        prefix = "Disarankan belajar" if has_ideal else "Waktu alternatif terbaik hari ini"
        summary_text = (
            f"{prefix} pukul {start_str}–{end_str} di {room_name} "
            f"(Skor {top['averageScore']:.0f}/100: {top['reason']})."
        )
    else:
        summary_text = f"Jam belajar aktif hari ini di {room_name} telah berakhir."

    room_ref.collection("recommendations").document(date_id).set({
        "date": date_id,
        "generatedAt": now_utc,
        "modelId": model_id,
        "status": forecast_mode,
        "hasIdealWindow": has_ideal,
        "bestWindows": best_windows,
        "hourlySlots": hourly_slots,
        "summaryText": summary_text,
    })

    # Perbarui pointer pada state/latest
    latest_ref.set({
        "forecastStatus": forecast_mode,
        "latestForecastId": forecast_id,
    }, merge=True)

    return {
        "roomId": room_id,
        "status": forecast_mode,
        "modelId": model_id,
        "forecastId": forecast_id,
        "dateId": date_id,
        "bestWindowCount": len(best_windows),
    }


def run_forecast_all_rooms(db: Client) -> list[dict[str, Any]]:
    results = []
    for doc in db.collection("rooms").stream():
        results.append(run_forecast_for_room(db, doc.id, doc.to_dict() or {}))
    return results