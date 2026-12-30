"""The tests use the settings beside them, also when an older version of the package is installed."""

import os
from pathlib import Path

os.environ["TREADMAP_CONFIG"] = str(Path(__file__).resolve().parents[1] / "config")
