from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    environment: str = os.getenv("DATALENS_ENV", "development")
    log_level: str = os.getenv("DATALENS_LOG_LEVEL", "INFO")
    data_dir: Path = Path(os.getenv("DATALENS_DATA_DIR", "data"))
    model_dir: Path = Path(os.getenv("DATALENS_MODEL_DIR", "models"))
    report_dir: Path = Path(os.getenv("DATALENS_REPORT_DIR", "reports"))

settings = Settings()
