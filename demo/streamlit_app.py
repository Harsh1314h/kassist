"""Entry point for the hosted public demo (Streamlit Community Cloud).

Deploy with *Main file path* `demo/streamlit_app.py` and Python 3.12; the platform reads
the pinned dependencies from `demo/requirements.txt` next to this file. Put the Groq key
in the app's Secrets as `GROQ_API_KEY = "..."`. See docs/DEMO.md.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KASSIST_DEMO", "1")
for folder in (ROOT / "src", ROOT / "ui"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

runpy.run_path(str(ROOT / "ui" / "app.py"), run_name="__main__")
