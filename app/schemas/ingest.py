from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

SensorState = Literal["ok", "error", "disconnected"]


class SensorStatusMap(BaseModel):
    dht22: SensorState = "ok"
    bh1750: SensorState = "ok"
    max4466: SensorState = "ok"


class IngestPayload(BaseModel):
    readingId: str = Field(..., min_length=4, max_length=128)
    measuredAt: datetime  # ISO-8601 UTC dari NTP ESP32, mis. 2026-12-05T09:15:00Z
    sampleCount: int = Field(..., ge=1, le=5000)
    timeSynced: bool = True

    temperatureC: float | None = Field(default=None, ge=-10.0, le=70.0)
    humidityPct: float | None = Field(default=None, ge=0.0, le=100.0)
    illuminanceLux: float | None = Field(default=None, ge=0.0, le=100000.0)
    soundAvgP2P: float | None = Field(default=None, ge=0.0, le=4095.0)
    soundPeakP2P: float | None = Field(default=None, ge=0.0, le=4095.0)
    soundVolts: float | None = Field(default=None, ge=0.0, le=3.5)

    sensorStatus: SensorStatusMap = Field(default_factory=SensorStatusMap)


class IngestResponse(BaseModel):
    status: Literal["stored", "duplicate"]
    roomId: str
    readingId: str
    estimatedNoiseDba: float | None = None
    currentSuitabilityScore: float | None = None