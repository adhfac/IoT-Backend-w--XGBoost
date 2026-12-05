import hashlib
import hmac
import math
from datetime import datetime, timedelta, timezone
from fastapi import HTTPException, status
from google.cloud import firestore
from google.cloud.firestore import Client, Transaction

from app.core.config import settings
from app.schemas.ingest import IngestPayload, IngestResponse
from app.services.scoring_service import compute_suitability_score


def hash_device_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def estimate_noise_dba(sound_volts: float | None, calibration_offset: float) -> float | None:
    if sound_volts is None:
        return None
    safe_volts = max(sound_volts, 1e-4)
    dba = 20.0 * math.log10(safe_volts) + calibration_offset
    return round(max(20.0, min(110.0, dba)), 2)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _update_running_avg(prev_avg: float | None, prev_count: int, new_val: float | None):
    if new_val is None:
        return prev_avg, prev_count
    if prev_count <= 0 or prev_avg is None:
        return round(new_val, 3), 1
    updated = ((prev_avg * prev_count) + new_val) / (prev_count + 1)
    return round(updated, 3), prev_count + 1


def process_ingestion(
    db: Client,
    device_id: str,
    device_token: str,
    payload: IngestPayload,
) -> IngestResponse:
    # 1. Verifikasi rahasia perangkat dari collection internal deviceSecrets
    secret_snap = db.collection("deviceSecrets").document(device_id).get()
    if not secret_snap.exists:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Perangkat tidak terdaftar")

    expected_hash = (secret_snap.to_dict() or {}).get("tokenHash", "")
    provided_hash = hash_device_token(device_token)
    if not expected_hash or not hmac.compare_digest(expected_hash, provided_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token perangkat tidak valid")

    # 2. Ambil metadata perangkat dan penempatan aktif
    device_ref = db.collection("devices").document(device_id)
    device_snap = device_ref.get()
    if not device_snap.exists:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dokumen perangkat tidak ditemukan")

    device_data = device_snap.to_dict() or {}
    active_assignment_id = device_data.get("activeAssignmentId")
    if not active_assignment_id:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Perangkat belum ditempatkan di ruangan")

    assignment_snap = device_ref.collection("assignments").document(active_assignment_id).get()
    if not assignment_snap.exists:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Dokumen penempatan aktif tidak ditemukan")

    room_id = (assignment_snap.to_dict() or {}).get("roomId")
    if not room_id:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Penempatan tidak memiliki roomId")

    room_ref = db.collection("rooms").document(room_id)
    room_snap = room_ref.get()
    if not room_snap.exists:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dokumen ruangan tidak ditemukan")

    room_data = room_snap.to_dict() or {}
    ventilation_type = room_data.get("ventilationType", "natural")
    noise_offset = float(device_data.get("noiseCalibrationOffset", 61.0))

    # 3. Validasi waktu ukur & hitung field turunan
    now_utc = datetime.now(timezone.utc)
    measured_at = _to_utc(payload.measuredAt) if payload.timeSynced else now_utc
    if measured_at > now_utc + timedelta(seconds=settings.MAX_FUTURE_DRIFT_SECONDS):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="measuredAt terlalu jauh di masa depan")

    expire_at = measured_at + timedelta(days=settings.RAW_READING_TTL_DAYS)
    estimated_dba = estimate_noise_dba(payload.soundVolts, noise_offset)

    hour_start = measured_at.replace(minute=0, second=0, microsecond=0)
    hour_id = hour_start.strftime("%Y%m%d%H")

    reading_ref = room_ref.collection("readings").document(payload.readingId)
    hourly_ref = room_ref.collection("hourlySummaries").document(hour_id)
    latest_ref = room_ref.collection("state").document("latest")

    # 4. Transaksi atomik: cek duplikat, simpan reading, update hourlySummaries & state/latest
    @firestore.transactional
    def _run_tx(transaction: Transaction) -> tuple[str, float | None]:
        # Semua operasi READ wajib dijalankan sebelum WRITE
        existing_reading = reading_ref.get(transaction=transaction)
        existing_hourly = hourly_ref.get(transaction=transaction)
        existing_latest = latest_ref.get(transaction=transaction)

        if existing_reading.exists:
            latest_dict = existing_latest.to_dict() if existing_latest.exists else {}
            return "duplicate", latest_dict.get("currentSuitabilityScore")

        # --- Siapkan dokumen readings/{readingId} ---
        quality_flags = {
            "hasNullSensor": any(
                v is None
                for v in (
                    payload.temperatureC,
                    payload.humidityPct,
                    payload.illuminanceLux,
                    payload.soundAvgP2P,
                )
            ),
            "lateUploadSeconds": max(0, int((now_utc - measured_at).total_seconds())),
        }
        reading_doc = {
            "deviceId": device_id,
            "assignmentId": active_assignment_id,
            "measuredAt": measured_at,
            "receivedAt": now_utc,
            "expireAt": expire_at,
            "temperatureC": payload.temperatureC,
            "humidityPct": payload.humidityPct,
            "illuminanceLux": payload.illuminanceLux,
            "soundAvgP2P": payload.soundAvgP2P,
            "soundPeakP2P": payload.soundPeakP2P,
            "soundVolts": payload.soundVolts,
            "estimatedNoiseDba": estimated_dba,
            "sampleCount": payload.sampleCount,
            "quality": quality_flags,
            "timeSynced": payload.timeSynced,
        }

        # --- Siapkan dokumen hourlySummaries/{hourId} ---
        h = existing_hourly.to_dict() if existing_hourly.exists else {}
        vc = dict(h.get("validCounts", {}))

        avg_temp, vc["temp"] = _update_running_avg(h.get("avgTempC"), vc.get("temp", 0), payload.temperatureC)
        avg_hum, vc["hum"] = _update_running_avg(h.get("avgHumidityPct"), vc.get("hum", 0), payload.humidityPct)
        avg_lux, vc["lux"] = _update_running_avg(h.get("avgLux"), vc.get("lux", 0), payload.illuminanceLux)
        avg_p2p, vc["soundP2P"] = _update_running_avg(h.get("avgSoundP2P"), vc.get("soundP2P", 0), payload.soundAvgP2P)
        avg_dba, vc["noiseDba"] = _update_running_avg(h.get("avgNoiseDba"), vc.get("noiseDba", 0), estimated_dba)

        min_temp = h.get("minTempC")
        max_temp = h.get("maxTempC")
        if payload.temperatureC is not None:
            min_temp = payload.temperatureC if min_temp is None else min(min_temp, payload.temperatureC)
            max_temp = payload.temperatureC if max_temp is None else max(max_temp, payload.temperatureC)

        max_p2p = h.get("maxSoundP2P")
        if payload.soundPeakP2P is not None:
            max_p2p = payload.soundPeakP2P if max_p2p is None else max(max_p2p, payload.soundPeakP2P)

        hourly_doc = {
            "hourStartAt": hour_start,
            "count": int(h.get("count", 0)) + 1,
            "avgTempC": avg_temp,
            "minTempC": min_temp,
            "maxTempC": max_temp,
            "avgHumidityPct": avg_hum,
            "avgLux": avg_lux,
            "avgSoundP2P": avg_p2p,
            "maxSoundP2P": max_p2p,
            "avgNoiseDba": avg_dba,
            "validCounts": vc,
        }

        # --- Siapkan dokumen state/latest (jangan timpa data yang lebih baru) ---
        latest = dict(existing_latest.to_dict() or {}) if existing_latest.exists else {}

        def _merge_metric(key: str, new_val: float | None):
            current = latest.get(key)
            if new_val is None:
                return current
            if not isinstance(current, dict) or current.get("measuredAt") is None:
                return {"value": new_val, "measuredAt": measured_at}
            curr_dt = _to_utc(current["measuredAt"])
            if measured_at >= curr_dt:
                return {"value": new_val, "measuredAt": measured_at}
            return current

        latest_temp = _merge_metric("temperature", payload.temperatureC)
        latest_hum = _merge_metric("humidity", payload.humidityPct)
        latest_lux = _merge_metric("illuminance", payload.illuminanceLux)
        latest_sound = _merge_metric("sound", estimated_dba)

        prev_status_time = latest.get("lastMeasuredAt")
        is_newer_packet = (prev_status_time is None) or (measured_at >= _to_utc(prev_status_time))

        current_score = compute_suitability_score(
            temperature_c=(latest_temp or {}).get("value"),
            humidity_pct=(latest_hum or {}).get("value"),
            illuminance_lux=(latest_lux or {}).get("value"),
            noise_dba=(latest_sound or {}).get("value"),
            ventilation_type=ventilation_type,
        )

        latest_doc = {
            "deviceId": device_id,
            "lastReceivedAt": now_utc,
            "lastMeasuredAt": measured_at if is_newer_packet else prev_status_time,
            "temperature": latest_temp,
            "humidity": latest_hum,
            "illuminance": latest_lux,
            "sound": latest_sound,
            "sensorStatus": payload.sensorStatus.model_dump() if is_newer_packet else latest.get("sensorStatus", payload.sensorStatus.model_dump()),
            "forecastStatus": latest.get("forecastStatus", "insufficient_history"),
            "latestForecastId": latest.get("latestForecastId", None),
            "currentSuitabilityScore": current_score,
        }

        # --- Eksekusi WRITE ---
        transaction.set(reading_ref, reading_doc)
        transaction.set(hourly_ref, hourly_doc, merge=True)
        transaction.set(latest_ref, latest_doc, merge=True)
        transaction.update(device_ref, {"lastSeenAt": now_utc})

        return "stored", current_score

    tx_status, current_score = _run_tx(db.transaction())

    return IngestResponse(
        status=tx_status,
        roomId=room_id,
        readingId=payload.readingId,
        estimatedNoiseDba=estimated_dba,
        currentSuitabilityScore=current_score,
    )