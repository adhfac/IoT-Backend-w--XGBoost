import base64
import json
import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore import Client
from app.core.config import settings

_db: Client | None = None


def get_firestore_client() -> Client:
    global _db
    if _db is not None:
        return _db

    if not firebase_admin._apps:
        if settings.FIREBASE_CREDENTIALS_B64:
            raw_json = base64.b64decode(settings.FIREBASE_CREDENTIALS_B64).decode("utf-8")
            cred = credentials.Certificate(json.loads(raw_json))
            firebase_admin.initialize_app(cred)
        elif settings.GOOGLE_APPLICATION_CREDENTIALS:
            cred = credentials.Certificate(settings.GOOGLE_APPLICATION_CREDENTIALS)
            firebase_admin.initialize_app(cred)
        else:
            # Fallback otomatis untuk Google Cloud Run (Application Default Credentials)
            firebase_admin.initialize_app()

    _db = firestore.client()
    return _db