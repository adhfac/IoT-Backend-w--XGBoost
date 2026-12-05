import argparse
import math
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from app.core.config import settings
from app.core.firebase import get_firestore_client
from app.services.feature_service import (
    DAILY_SLOT_FEATURE_NAMES,
    SHORT_HORIZONS,
    SHORT_TERM_FEATURE_NAMES,
    TARGET_COLUMNS,
)


def fetch_room_dataframe(room_id: str) -> tuple[pd.DataFrame, str]:
    db = get_firestore_client()
    room_doc = db.collection("rooms").document(room_id).get()
    if not room_doc.exists:
        raise ValueError(f"Ruangan '{room_id}' tidak ditemukan di Firestore.")
    tz_name = (room_doc.to_dict() or {}).get("timezone", "Asia/Jakarta")

    docs = db.collection("rooms").document(room_id).collection("readings").order_by("measuredAt").stream()
    rows = []
    for d in docs:
        item = d.to_dict() or {}
        if not item.get("timeSynced", True):
            continue
        rows.append({
            "measuredAt": pd.to_datetime(item["measuredAt"], utc=True),
            "temperatureC": item.get("temperatureC"),
            "humidityPct": item.get("humidityPct"),
            "illuminanceLux": item.get("illuminanceLux"),
            "soundAvgP2P": item.get("soundAvgP2P"),
            "estimatedNoiseDba": item.get("estimatedNoiseDba"),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"Belum ada data readings valid untuk ruangan '{room_id}'.")
    df = df.sort_values("measuredAt").drop_duplicates(subset=["measuredAt"]).reset_index(drop=True)
    return df, tz_name


def build_training_features(df: pd.DataFrame, tz_name: str) -> pd.DataFrame:
    feat_df = df.copy()
    local_ts = feat_df["measuredAt"].dt.tz_convert(ZoneInfo(tz_name))
    hour_frac = local_ts.dt.hour + (local_ts.dt.minute / 60.0)

    feat_df["hour_sin"] = np.sin(2.0 * math.pi * hour_frac / 24.0)
    feat_df["hour_cos"] = np.cos(2.0 * math.pi * hour_frac / 24.0)
    feat_df["dow_sin"] = np.sin(2.0 * math.pi * local_ts.dt.dayofweek / 7.0)
    feat_df["dow_cos"] = np.cos(2.0 * math.pi * local_ts.dt.dayofweek / 7.0)

    indexed = feat_df.set_index("measuredAt")
    for col in TARGET_COLUMNS:
        series = indexed[col].astype(float)
        feat_df[f"{col}_last"] = series.values
        feat_df[f"{col}_mean15"] = series.rolling("15min", min_periods=1).mean().values
        feat_df[f"{col}_mean60"] = series.rolling("60min", min_periods=1).mean().values

        # Nilai ~30 menit sebelumnya untuk delta30
        prev_df = pd.merge_asof(
            pd.DataFrame({"lookup": feat_df["measuredAt"] - pd.Timedelta(minutes=30)}),
            feat_df[["measuredAt", col]].rename(columns={"measuredAt": "prev_t", col: "prev_v"}),
            left_on="lookup",
            right_on="prev_t",
            direction="backward",
            tolerance=pd.Timedelta(minutes=10),
        )
        feat_df[f"{col}_delta30"] = feat_df[col].astype(float) - prev_df["prev_v"].astype(float)

    return feat_df


def _make_xgb() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=25,
    )


def train_room_model(room_id: str) -> None:
    df, tz_name = fetch_room_dataframe(room_id)
    if len(df) < 120:
        raise ValueError(f"Data baru {len(df)} baris; kumpulkan minimal 120 baris (idealnya 3–4 minggu) sebelum training.")

    feat_df = build_training_features(df, tz_name)
    short_models: dict[int, dict[str, XGBRegressor]] = {h: {} for h in SHORT_HORIZONS}
    metrics_report: dict[str, dict] = {}

    # 1. Latih model jangka pendek (30, 60, 120 menit) + bandingkan dengan baseline persistence
    for h in SHORT_HORIZONS:
        shifted_lookup = pd.DataFrame({
            "row_idx": np.arange(len(feat_df)),
            "target_time": feat_df["measuredAt"] + pd.Timedelta(minutes=h),
        })
        targets_aligned = pd.merge_asof(
            shifted_lookup,
            df[["measuredAt"] + TARGET_COLUMNS].rename(columns={"measuredAt": "actual_time"}),
            left_on="target_time",
            right_on="actual_time",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=5),
        )

        metrics_report[f"m{h}"] = {}
        for col in TARGET_COLUMNS:
            y_all = targets_aligned[col].astype(float)
            valid_mask = y_all.notna()
            X_valid = feat_df.loc[valid_mask, SHORT_TERM_FEATURE_NAMES].reset_index(drop=True)
            y_valid = y_all.loc[valid_mask].reset_index(drop=True)
            baseline_valid = feat_df.loc[valid_mask, f"{col}_last"].reset_index(drop=True)

            if len(X_valid) < 60:
                continue

            # Pemisahan kronologis: 70% train, 15% val, 15% test
            n = len(X_valid)
            i_train = int(n * 0.70)
            i_val = int(n * 0.85)

            model = _make_xgb()
            model.fit(
                X_valid.iloc[:i_train],
                y_valid.iloc[:i_train],
                eval_set=[(X_valid.iloc[i_train:i_val], y_valid.iloc[i_train:i_val])],
                verbose=False,
            )

            X_test = X_valid.iloc[i_val:]
            y_test = y_valid.iloc[i_val:]
            y_pred = model.predict(X_test)

            xgb_mae = float(mean_absolute_error(y_test, y_pred))
            xgb_rmse = float(root_mean_squared_error(y_test, y_pred))

            # Evaluasi baseline persistence pada baris test yang nilai terakhirnya tidak NaN
            base_test = baseline_valid.iloc[i_val:]
            base_mask = base_test.notna()
            base_mae = float(mean_absolute_error(y_test[base_mask], base_test[base_mask])) if base_mask.any() else None
            base_rmse = float(root_mean_squared_error(y_test[base_mask], base_test[base_mask])) if base_mask.any() else None

            short_models[h][col] = model
            metrics_report[f"m{h}"][col] = {
                "xgb_mae": round(xgb_mae, 3),
                "xgb_rmse": round(xgb_rmse, 3),
                "baseline_mae": round(base_mae, 3) if base_mae is not None else None,
                "baseline_rmse": round(base_rmse, 3) if base_rmse is not None else None,
            }

    # 2. Latih model proyeksi slot harian (lead 3, 6, 9 jam untuk sisa hari berjalan)
    daily_frames = []
    for lead_h in [3, 6, 9]:
        lookup = pd.DataFrame({
            "anchor_idx": np.arange(len(df)),
            "target_time": df["measuredAt"] + pd.Timedelta(hours=lead_h),
        })
        aligned = pd.merge_asof(
            lookup,
            df[["measuredAt"] + TARGET_COLUMNS].rename(
                columns={"measuredAt": "actual_time", **{c: f"y_{c}" for c in TARGET_COLUMNS}}
            ),
            left_on="target_time",
            right_on="actual_time",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=15),
        )
        local_t = aligned["target_time"].dt.tz_convert(ZoneInfo(tz_name))
        h_frac = local_t.dt.hour + (local_t.dt.minute / 60.0)
        part = pd.DataFrame({
            "target_hour_sin": np.sin(2.0 * math.pi * h_frac / 24.0),
            "target_hour_cos": np.cos(2.0 * math.pi * h_frac / 24.0),
            "target_dow_sin": np.sin(2.0 * math.pi * local_t.dt.dayofweek / 7.0),
            "target_dow_cos": np.cos(2.0 * math.pi * local_t.dt.dayofweek / 7.0),
            "lead_hours": float(lead_h),
            "anchor_temperatureC": df["temperatureC"].astype(float),
            "anchor_humidityPct": df["humidityPct"].astype(float),
            "anchor_illuminanceLux": df["illuminanceLux"].astype(float),
            "anchor_soundAvgP2P": df["soundAvgP2P"].astype(float),
            "anchor_estimatedNoiseDba": df["estimatedNoiseDba"].astype(float),
        })
        for col in TARGET_COLUMNS:
            part[f"y_{col}"] = aligned[f"y_{col}"].astype(float)
        daily_frames.append(part)

    daily_df = pd.concat(daily_frames, ignore_index=True)
    daily_models: dict[str, XGBRegressor] = {}
    for col in TARGET_COLUMNS:
        valid = daily_df[daily_df[f"y_{col}"].notna()]
        if len(valid) < 60:
            continue
        split = int(len(valid) * 0.85)
        d_model = _make_xgb()
        d_model.fit(
            valid[DAILY_SLOT_FEATURE_NAMES].iloc[:split],
            valid[f"y_{col}"].iloc[:split],
            eval_set=[(valid[DAILY_SLOT_FEATURE_NAMES].iloc[split:], valid[f"y_{col}"].iloc[split:])],
            verbose=False,
        )
        daily_models[col] = d_model

    # 3. Simpan artefak .joblib & daftarkan metadata ke Firestore models/{modelId}
    os.makedirs(settings.MODEL_DIR, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    version = now_utc.strftime("v%Y%m%d_%H%M")
    model_id = f"xgb_{room_id}_{version}"
    artifact_path = os.path.join(settings.MODEL_DIR, f"{room_id}_xgb.joblib")

    bundle = {
        "modelId": model_id,
        "roomId": room_id,
        "version": version,
        "algorithm": "XGBoostRegressor",
        "trainedAt": now_utc.isoformat(),
        "short_models": short_models,
        "daily_models": daily_models,
        "metrics": metrics_report,
    }
    joblib.dump(bundle, artifact_path, compress=3)

    db = get_firestore_client()
    db.collection("models").document(model_id).set({
        "algorithm": "XGBoostRegressor",
        "version": version,
        "artifactPath": artifact_path,
        "status": "active",
        "scopeRoomId": room_id,
        "trainedAt": now_utc,
        "trainingStartAt": df["measuredAt"].iloc[0].to_pydatetime(),
        "trainingEndAt": df["measuredAt"].iloc[-1].to_pydatetime(),
        "featureConfig": {
            "shortFeatures": SHORT_TERM_FEATURE_NAMES,
            "dailyFeatures": DAILY_SLOT_FEATURE_NAMES,
        },
        "metrics": metrics_report,
    })

    print(f"[OK] Model tersimpan: {artifact_path} ({os.path.getsize(artifact_path)/1024:.1f} KB)")
    print(f"[OK] Metadata terdaftar di Firestore: models/{model_id}")
    print("Ringkasan evaluasi test (XGBoost vs Baseline Persistence):")
    for h_key, cols in metrics_report.items():
        print(f"  Horizon {h_key}: {cols}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--room-id", required=True, help="Contoh: ruang_a")
    args = parser.parse_args()
    train_room_model(args.room_id)