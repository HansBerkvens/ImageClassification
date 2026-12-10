import logging
import sys
from datetime import datetime
from pathlib import Path

LOGS_DIR = Path(__file__).resolve().parent / "logs"


def set_logging(name: str, console: bool = True) -> Path:
    """Send INFO and higher log records to a timestamped file in LOGS_DIR, and optionally to stdout.

    Replaces the handlers of any earlier call, so a live console can call it again for a new run.

    Args:
        name: Prefix of the log file name, e.g. the script that runs.
        console: If True, also write the records to stdout.

    Returns:
        Path of the log file.
    """
    LOGS_DIR.mkdir(exist_ok=True)
    log_file = LOGS_DIR / f"{name}_{datetime.now():%Y-%m-%d__%H%M%S}.log"
    handlers = [logging.FileHandler(log_file, mode="w", encoding="utf-8")]
    if console:
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s\t\t%(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return log_file
