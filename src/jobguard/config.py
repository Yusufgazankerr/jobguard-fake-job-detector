from pathlib import Path

# Base directory of the project (root folder)
BASE_DIR = Path(__file__).resolve().parents[2]

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Default raw dataset path (you can change the filename if needed)
FAKE_JOB_CSV = RAW_DATA_DIR / "fake_job_postings.csv"