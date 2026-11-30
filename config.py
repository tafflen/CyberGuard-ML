"""Central configuration for the CyberGuard ML insider threat detection project."""

from pathlib import Path

# Reproducibility
RANDOM_SEED = 42
EVAL_SEEDS = [42, 101, 202, 303, 404]

# Directory paths
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
USER_DAY_PATH = PROCESSED_DATA_DIR / "user_day.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Dataset settings (CERT r4.2)
DATASET_RELEASE = "4.2"
CHUNK_SIZE = 200_000
# Set to an integer (e.g. 300) for low-memory machines; None uses all users.
# Insider users are always retained in any sampled subset.
SAMPLE_USERS: int | None = None

# Time & activity definitions
DATE_FORMAT = "%m/%d/%Y %H:%M:%S"
WORK_START_HOUR = 8   # inclusive (08:00)
WORK_END_HOUR = 18    # exclusive (18:00) -> off-hours if hour < 8 or hour >= 18
COMPANY_DOMAINS = ("dtaa.com",)

# Simple domain/keyword lists for HTTP feature engineering
JOB_SITE_KEYWORDS = (
    "indeed",
    "monster",
    "linkedin",
    "careerbuilder",
    "simplyhired",
    "glassdoor",
    "ziprecruiter",
    "dice.com",
    "snagajob",
    "job",
)

CLOUD_STORAGE_KEYWORDS = (
    "dropbox",
    "drive.google",
    "docs.google",
    "box.com",
    "onedrive",
    "skydrive",
    "mega.nz",
    "mediafire",
    "rapidshare",
    "sendspace",
    "wikileaks",
)

# Train / test split settings
TRAIN_FRACTION = 0.70
# Optional explicit cutoff date (YYYY-MM-DD); None computes ~70% chronological split.
SPLIT_DATE: str | None = None
MIN_INSIDERS_FOR_USER_SPLIT = 6

# Model & baseline hyperparameters
BASELINE_PERCENTILE = 99
IF_CONTAMINATION = 0.01
VAL_FRACTION_WITHIN_TRAIN = 0.20

# Key behavioral count columns used for historical and peer z-scores
KEY_COUNT_COLS = [
    "logon_count",
    "offhours_logon_count",
    "usb_connect_count",
    "file_activity_count",
    "emails_sent_count",
    "external_email_count",
    "http_request_count",
    "job_site_visits",
    "cloud_storage_visits",
]
