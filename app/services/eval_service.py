from datetime import datetime, timedelta, timezone
from typing import Any
from google.cloud import firestore
from google.cloud.firestore import Client

from app.core.config import settings
from app.services.feature_service import SHORT_HORIZONS
from app.services.scoring_service import evaluate_prediction_suitability


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def evaluate_room_forecasts(db: Client, room_id: str, room_data: dict[str, Any]) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    window_delta = timedelta(minutes=settings.EVAL_MATCH_WINDOW_MINUTES)
    vent_type = room_data.get("ventilationType", "natural")
    room_ref = db.collection("rooms").document(room_id)

    recent_forecasts = list(
        room_ref.collection("forecasts")
        .order_by("generatedAt", direction=firestore.Query.DESCENDING)
        .limit(20)
        .stream()
    )

    evaluated_count = 0
    for fc_doc in recent_forecasts:
        fc = fc_doc.to_dict() or {}
        targets = fc.get("targets") or {}

        for h in SHORT_HORIZONS:
            t_data = targets.get(f"m{h}")
            if not t_data or not t_data.get("targetAt"):
                continue

            target_at = _to_utc(t_data["targetAt"])
            # Tunggu hingga targetAt + toleransi jendela selesai
            if now_utc < target_at + window_delta:
                continue

            eval_id = f"{fc_doc.id}_m{h}"
            eval_ref = room_ref.collection("forecastEvaluations").document(eval_id)
            if eval_ref.get().exists:
                continue

            # Cari reading aktual terdekat dalam ±5 menit
            candidates = list(
                room_ref.collection("readings")
                .where("measuredAt", ">=", target_at - window_delta)
                .where("measuredAt", "<=", target_at + window_delta)
                .stream()
            )

            if not candidates:
                eval_ref.set({
                    "forecastId": fc_doc.id,
                    "horizonMinutes": h,
                    "targetAt": target_at,
                    "evaluatedAt": now_utc,
                    "actualReadingId": None,
                    "actualMeasuredAt": None,
                    "actual": None,
                    "absoluteError": None,
                    "predictedSuitable": t_data.get("isRecommended"),
                    "actualSuitable": None,
                    "status": "missing_actual",
                })
                evaluated_count += 1
                continue

            best_doc = min(
                candidates,
                key=lambda d: abs((_to_utc(d.to_dict()["measuredAt"]) - target_at).total_seconds()),
            )
            actual = best_doc.to_dict() or {}

            actual_map = {
                "temperatureC": actual.get("temperatureC"),
                "humidityPct": actual.get("humidityPct"),
                "illuminanceLux": actual.get("illuminanceLux"),
                "soundP2P": actual.get("soundAvgP2P"),
                "estimatedNoiseDba": actual.get("estimatedNoiseDba"),
            }

            abs_error: dict[str, float | None] = {}
            for k in actual_map:
                p_val = t_data.get(k)
                a_val = actual_map[k]
                abs_error[k] = round(abs(float(p_val) - float(a_val)), 3) if (p_val is not None and a_val is not None) else None

            _, actual_suitable, _ = evaluate_prediction_suitability(
                temperature_c=actual_map["temperatureC"],
                humidity_pct=actual_map["humidityPct"],
                illuminance_lux=actual_map["illuminanceLux"],
                noise_dba=actual_map["estimatedNoiseDba"],
                ventilation_type=vent_type,
            )

            eval_ref.set({
                "forecastId": fc_doc.id,
                "horizonMinutes": h,
                "targetAt": target_at,
                "evaluatedAt": now_utc,
                "actualReadingId": best_doc.id,
                "actualMeasuredAt": actual.get("measuredAt"),
                "actual": actual_map,
                "absoluteError": abs_error,
                "predictedSuitable": t_data.get("isRecommended"),
                "actualSuitable": actual_suitable,
                "status": "evaluated",
            })
            evaluated_count += 1

    return {"roomId": room_id, "newlyEvaluated": evaluated_count}


def evaluate_all_rooms(db: Client) -> list[dict[str, Any]]:
    return [
        evaluate_room_forecasts(db, doc.id, doc.to_dict() or {})
        for doc in db.collection("rooms").stream()
    ]