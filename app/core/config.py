import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    GOOGLE_APPLICATION_CREDENTIALS: str = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    FIREBASE_CREDENTIALS_B64: str = os.getenv("FIREBASE_CREDENTIALS_B64", "")
    JOB_API_KEY: str = os.getenv("JOB_API_KEY", "dev-job-key")
    RAW_READING_TTL_DAYS: int = int(os.getenv("RAW_READING_TTL_DAYS", "45"))
    MAX_FUTURE_DRIFT_SECONDS: int = 300

    # Konfigurasi prediksi, rekomendasi, dan evaluasi
    MODEL_DIR: str = os.getenv("MODEL_DIR", "./models_store")
    STALE_DATA_MINUTES: int = 15
    RECOMMENDATION_SCORE_THRESHOLD: float = 75.0
    EVAL_MATCH_WINDOW_MINUTES: int = 5


settings = Settings()