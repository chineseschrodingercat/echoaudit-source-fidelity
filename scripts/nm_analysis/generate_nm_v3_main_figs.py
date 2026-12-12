"""Generate all five main figures from the v3.4 submission tables."""
from pathlib import Path
import subprocess
import os
import sys

if __name__ == "__main__":
    os.environ.setdefault("ECHOAUDIT_ROOT", str(Path(__file__).resolve().parents[2]))
    for script in ("generate_nm_v34_overview.py", "generate_nm_v34_panels.py"):
        subprocess.run([sys.executable, "-B", str(Path(__file__).with_name(script))], check=True)
