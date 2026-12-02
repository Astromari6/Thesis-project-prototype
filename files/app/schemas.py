from typing import List, Optional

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
