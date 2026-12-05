from fastapi import FastAPI, Header, HTTPException, status
from app.core.config import settings
from app.core.firebase import get_firestore_client
from app.schemas.ingest import IngestPayload, IngestResponse
from app.services.eval_service import evaluate_all_rooms
from app.services.forecast_service import run_forecast_all_rooms
from app.services.ingestion_service import process_ingestion

app = FastAPI(
    title="IoT Study Room Backend API",
    version="1.1.0",
)


def _verify_job_key(x_job_key: str) -> None:
    if x_job_key != settings.JOB_API_KEY:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Kunci job tidak valid")


@app.get("/health")
def health_check():
    db = get_firestore_client()
    return {"status": "ok", "firestoreProject": db.project}


@app.post("/api/v1/ingest", response_model=IngestResponse)
def ingest_sensor_data(
    payload: IngestPayload,
    x_device_id: str = Header(..., alias="X-Device-Id"),
    x_device_token: str = Header(..., alias="X-Device-Token"),
):
    db = get_firestore_client()
    return process_ingestion(
        db=db,
        device_id=x_device_id,
        device_token=x_device_token,
        payload=payload,
    )


@app.post("/api/v1/jobs/predict")
def trigger_predict_job(x_job_key: str = Header(..., alias="X-Job-Key")):
    _verify_job_key(x_job_key)
    db = get_firestore_client()
    results = run_forecast_all_rooms(db)
    return {"status": "completed", "rooms": results}


@app.post("/api/v1/jobs/evaluate")
def trigger_evaluate_job(x_job_key: str = Header(..., alias="X-Job-Key")):
    _verify_job_key(x_job_key)
    db = get_firestore_client()
    results = evaluate_all_rooms(db)
    return {"status": "completed", "rooms": results}