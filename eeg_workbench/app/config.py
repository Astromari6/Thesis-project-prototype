import os
from pathlib import Path

# Override with EEG_DB_PATH
DB_PATH = Path(
    os.environ.get("EEG_DB_PATH", Path(__file__).resolve().parent.parent / "data" / "eeg.db")
)

MAX_SAMPLES_PER_CHUNK = 5_000   # per POST
MAX_SAMPLES_PER_READ = 100_000  # per GET
