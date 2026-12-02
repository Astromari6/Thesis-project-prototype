from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    subject_id: str = Field(min_length=1, max_length=64)
    sample_rate: float = Field(gt=0, le=100_000)
    channel_names: List[str] = Field(min_length=1, max_length=512)
    source: str = "unknown"
    device: Optional[str] = None
    units: str = "uV"
    notes: Optional[str] = None
    start_time_utc: Optional[str] = None   # ISO 8601; defaults to "now"


class ChunkIn(BaseModel):
    start_sample: int = Field(ge=0)
    samples: List[List[float]] = Field(min_length=1)   # shape (n_samples, n_channels)


class EventIn(BaseModel):
    sample_index: int = Field(ge=0)
    label: str = Field(min_length=1, max_length=128)
    duration_samples: int = Field(default=0, ge=0)


class CompareIn(BaseModel):
    session_ids: List[int] = Field(min_length=1)
    classifiers: Optional[List[str]] = None          # default: all
    epoch_s: float = Field(2.0, ge=0.5, le=30)
    labels: Optional[List[str]] = None               # default: every event label
    feature_set: str = "log_power"
    cv_mode: Literal["events", "sessions"] = "events"
    folds: int = Field(5, ge=2, le=10)


class TimelineIn(BaseModel):
    train_session_ids: List[int] = Field(min_length=1)
    target_session_id: int
    classifier: str
    positive_label: str
    epoch_s: float = Field(2.0, ge=0.5, le=30)
    step_s: float = Field(1.0, ge=0.1, le=30)
    labels: Optional[List[str]] = None
    feature_set: str = "log_power"


class DemoIn(BaseModel):
    minutes: float = Field(3.0, ge=0.5, le=30)
    block_s: float = Field(20.0, ge=2, le=120)
    seed: Optional[int] = None


class PhysionetIn(BaseModel):
    subject: int = Field(ge=1, le=109)
    run: int = Field(ge=1, le=14)


class SimulatorIn(BaseModel):
    seconds: float = Field(120.0, ge=5, le=3600)
    block_s: float = Field(20.0, ge=2, le=120)
