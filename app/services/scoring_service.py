import math
from datetime import datetime, timedelta
from typing import Any, Literal
from app.core.config import settings

VentilationType = Literal["ac", "natural"]

DEFAULT_WEIGHTS = {
    "temperature": 0.35,
    "illuminance": 0.25,
    "noise": 0.25,
    "humidity": 0.15,
}

# Batas ekstrem gelap (di bawah ini dianggap lampu mati / tidak layak belajar).
# Sesuaikan ke 5.0-10.0 jika posisi pemasangan sensor tetap tinggi/menghadap bawah
# sehingga bacaan ambient saat lampu menyala berada di bawah 15 lux.
MIN_USABLE_LUX = 15.0


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def score_temperature(temp_c: float, ventilation_type: VentilationType = "natural") -> float:
    # Mode natural ideal di 24-30 °C agar udara pagi/hujan yang sejuk tidak terkena penalti
    low, high = (24.0, 26.0) if ventilation_type == "ac" else (24.0, 30.0)
    if low <= temp_c <= high:
        return 100.0
    deviation = (low - temp_c) if temp_c < low else (temp_c - high)
    return _clamp(100.0 - deviation * 15.0)


def score_humidity(rh: float) -> float:
    if 40.0 <= rh <= 60.0:
        return 100.0
    deviation = (40.0 - rh) if rh < 40.0 else (rh - 60.0)
    return _clamp(100.0 - deviation * 3.0)


def score_illuminance(lux: float) -> float:
    if lux <= 0.0:
        return 0.0
    if 300.0 <= lux <= 500.0:
        return 100.0
    if lux < 300.0:
        # Kurva logaritmik (Weber-Fechner) mengacu ke ambang ideal 300 lux
        score = 100.0 * (math.log10(lux + 1.0) / math.log10(301.0))
        return _clamp(score)
    return _clamp(100.0 - (lux - 500.0) * 0.1)


def score_noise(dba: float) -> float:
    if dba <= 35.0:
        return 100.0
    return _clamp(100.0 - (dba - 35.0) * 4.0)


def compute_suitability_score(
    temperature_c: float | None,
    humidity_pct: float | None,
    illuminance_lux: float | None,
    noise_dba: float | None,
    ventilation_type: VentilationType = "natural",
) -> float | None:
    scores: dict[str, float] = {}
    if temperature_c is not None:
        scores["temperature"] = score_temperature(temperature_c, ventilation_type)
    if humidity_pct is not None:
        scores["humidity"] = score_humidity(humidity_pct)
    if illuminance_lux is not None:
        scores["illuminance"] = score_illuminance(illuminance_lux)
    if noise_dba is not None:
        scores["noise"] = score_noise(noise_dba)

    if not scores:
        return None

    total_weight = sum(DEFAULT_WEIGHTS[k] for k in scores)
    weighted_sum = sum(scores[k] * DEFAULT_WEIGHTS[k] for k in scores)
    return round(weighted_sum / total_weight, 2)


def has_extreme_parameter(
    temperature_c: float | None,
    illuminance_lux: float | None,
    noise_dba: float | None,
    ventilation_type: VentilationType = "natural",
) -> bool:
    max_temp = 29.0 if ventilation_type == "ac" else 33.0
    min_temp = 20.0 if ventilation_type == "ac" else 22.0
    if temperature_c is not None and (temperature_c > max_temp or temperature_c < min_temp):
        return True
    if illuminance_lux is not None and illuminance_lux < MIN_USABLE_LUX:
        return True
    if noise_dba is not None and noise_dba > 55.0:
        return True
    return False


def build_reason_text(
    temperature_c: float | None,
    humidity_pct: float | None,
    illuminance_lux: float | None,
    noise_dba: float | None,
    ventilation_type: VentilationType = "natural",
) -> str:
    notes: list[str] = []
    t_low, t_high = (24.0, 26.0) if ventilation_type == "ac" else (24.0, 30.0)

    if temperature_c is not None:
        if t_low <= temperature_c <= t_high:
            notes.append(f"suhu ideal ({temperature_c:.1f} °C)")
        elif temperature_c > t_high:
            notes.append(f"suhu agak hangat ({temperature_c:.1f} °C)")
        else:
            notes.append(f"suhu agak dingin ({temperature_c:.1f} °C)")

    if humidity_pct is not None:
        if 40.0 <= humidity_pct <= 60.0:
            notes.append(f"kelembapan nyaman ({humidity_pct:.0f} %RH)")
        else:
            notes.append(f"kelembapan {humidity_pct:.0f} %RH")

    if illuminance_lux is not None:
        if illuminance_lux < MIN_USABLE_LUX:
            notes.append(f"ruangan terlalu gelap ({illuminance_lux:.1f} lux)")
        elif illuminance_lux < 30.0:
            notes.append(f"pencahayaan redup ({illuminance_lux:.1f} lux, butuh lampu tambahan)")
        elif illuminance_lux < 100.0:
            notes.append(
                f"cahaya ambient cukup untuk layar ({illuminance_lux:.1f} lux; nyalakan lampu meja untuk membaca kertas)"
            )
        elif illuminance_lux < 300.0:
            notes.append(f"pencahayaan baik ({illuminance_lux:.0f} lux)")
        elif illuminance_lux <= 500.0:
            notes.append(f"pencahayaan optimal ({illuminance_lux:.0f} lux)")
        else:
            notes.append(f"pencahayaan terlalu terang ({illuminance_lux:.0f} lux)")

    if noise_dba is not None:
        if noise_dba <= 35.0:
            notes.append(f"tenang ({noise_dba:.1f} dBA)")
        else:
            notes.append(f"agak bising ({noise_dba:.1f} dBA)")

    return ", ".join(notes) if notes else "parameter lingkungan tidak lengkap"


def evaluate_prediction_suitability(
    temperature_c: float | None,
    humidity_pct: float | None,
    illuminance_lux: float | None,
    noise_dba: float | None,
    ventilation_type: VentilationType = "natural",
) -> tuple[float, bool, str]:
    score = compute_suitability_score(
        temperature_c=temperature_c,
        humidity_pct=humidity_pct,
        illuminance_lux=illuminance_lux,
        noise_dba=noise_dba,
        ventilation_type=ventilation_type,
    )
    safe_score = score if score is not None else 0.0
    extreme = has_extreme_parameter(temperature_c, illuminance_lux, noise_dba, ventilation_type)
    is_recommended = (safe_score >= settings.RECOMMENDATION_SCORE_THRESHOLD) and (not extreme)
    reason = build_reason_text(temperature_c, humidity_pct, illuminance_lux, noise_dba, ventilation_type)
    return safe_score, is_recommended, reason


def _avg_non_null(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    return round(sum(valid) / len(valid), 2) if valid else None


def group_best_windows(
    slots: list[dict[str, Any]],
    ventilation_type: VentilationType = "natural",
    slot_minutes: int = 30,
) -> tuple[list[dict[str, Any]], bool]:
    """Mengelompokkan slot berurutan yang direkomendasikan menjadi blok waktu."""
    windows: list[dict[str, Any]] = []
    current_group: list[dict[str, Any]] = []

    def _flush_group(group: list[dict[str, Any]], is_fallback: bool = False):
        avg_temp = _avg_non_null([s["temperatureC"] for s in group])
        avg_hum = _avg_non_null([s["humidityPct"] for s in group])
        avg_lux = _avg_non_null([s["illuminanceLux"] for s in group])
        avg_dba = _avg_non_null([s["estimatedNoiseDba"] for s in group])
        avg_score = round(sum(s["suitabilityScore"] for s in group) / len(group), 2)
        reason = build_reason_text(avg_temp, avg_hum, avg_lux, avg_dba, ventilation_type)
        if is_fallback:
            reason = f"Opsi alternatif terbaik hari ini (belum mencapai skor ideal): {reason}"
        start_at: datetime = group[0]["slotAt"]
        end_at: datetime = group[-1]["slotAt"] + timedelta(minutes=slot_minutes)
        windows.append({
            "startAt": start_at,
            "endAt": end_at,
            "averageScore": avg_score,
            "predictedAvgTempC": avg_temp,
            "predictedAvgHumidityPct": avg_hum,
            "predictedAvgLux": avg_lux,
            "predictedAvgNoiseDba": avg_dba,
            "reason": reason,
        })

    for slot in slots:
        if slot["isRecommended"]:
            current_group.append(slot)
        else:
            if current_group:
                _flush_group(current_group)
                current_group = []
    if current_group:
        _flush_group(current_group)

    if windows:
        windows.sort(key=lambda w: w["averageScore"], reverse=True)
        return windows, True

    # Jika tidak ada slot yang memenuhi ambang rekomendasi, prioritaskan slot non-ekstrem
    if slots:
        non_extreme = [
            s for s in slots
            if not has_extreme_parameter(
                s["temperatureC"], s["illuminanceLux"], s["estimatedNoiseDba"], ventilation_type
            )
        ]
        candidates = non_extreme if non_extreme else slots
        best_single = max(candidates, key=lambda s: s["suitabilityScore"])
        _flush_group([best_single], is_fallback=True)
    return windows, False