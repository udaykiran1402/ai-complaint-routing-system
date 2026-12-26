"""Private deployment entry point. Never falls back to the public sandbox."""
import os
import runpy
from pathlib import Path

os.environ["COMPLAINT_PLATFORM_MODE"] = "private"
runpy.run_path(str(Path(__file__).with_name("dashboard.py")), run_name="__main__")
