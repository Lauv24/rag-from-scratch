"""Exit 0 if a model answers a one-line prompt right now, 1 otherwise (used to wait out free-tier rate limits).

  python scripts/probe_model.py mistral-small-3.2-24b --endpoint freellmapi
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ragscratch.llm import LLMError, chat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--endpoint", default="freellmapi")
a = ap.parse_args()
try:
    r = chat([{"role": "user", "content": "Reply with: OK"}], a.model, a.endpoint, max_tokens=50, timeout=30, retries=0)
    print(f"available ({r.model_served}, {r.seconds:.1f}s)")
    sys.exit(0)
except LLMError as e:
    print(f"unavailable: {str(e)[:100]}")
    sys.exit(1)
