import secrets
from datetime import datetime, timezone
from app.core.firebase import get_firestore_client
from app.services.ingestion_service import hash_device_token

OWNER_UID = "1yL37JAc2td7aRaB6RFq7VoBGvB3"


def seed_room_and_device(room_id: str, room_name: str, vent_type: str, device_id: str, assignment_id: str):
    db = get_firestore_client()
    now = datetime.now(timezone.utc)
    raw_token = secrets.token_urlsafe(32)

    db.collection("rooms").document(room_id).set({
        "ownerId": OWNER_UID,
        "name": room_name,
        "description": f"Ruang belajar ({vent_type})",
        "timezone": "Asia/Jakarta",
        "ventilationType": vent_type,
        "activeDeviceId": device_id,
        "thresholdConfig": {"studyStartHour": 7, "studyEndHour": 22},
        "createdAt": now,
        "updatedAt": now,
    })

    device_ref = db.collection("devices").document(device_id)
    device_ref.set({
        "ownerId": OWNER_UID,
        "name": f"Sensor Node {room_name}",
        "firmwareVersion": "1.0.0",
        "activeAssignmentId": assignment_id,
        "samplingIntervalSeconds": 300,
        "noiseCalibrationOffset": 61.0,
        "lastSeenAt": None,
        "createdAt": now,
    })

    device_ref.collection("assignments").document(assignment_id).set({
        "roomId": room_id,
        "sensorPosition": "Meja belajar utama",
        "startedAt": now,
        "endedAt": None,
    })

    db.collection("deviceSecrets").document(device_id).set({
        "tokenHash": hash_device_token(raw_token),
        "createdAt": now,
    })

    print(f"[OK] {room_id} <-> {device_id}")
    print(f"     X-Device-Id    : {device_id}")
    print(f"     X-Device-Token : {raw_token}\n")


if __name__ == "__main__":
    seed_room_and_device("ruang_a", "Ruangan A", "natural", "esp32_a", "penempatan_a1")
    seed_room_and_device("ruang_b", "Ruangan B", "ac", "esp32_b", "penempatan_b1")