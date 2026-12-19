"""Path bootstrap: reuse the Phase 0/1 modules (model registry, metrics, solver adapters)."""
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
PHASE01_DIR = THIS_DIR.parent / "phase01_multisolver"
for _p in (str(THIS_DIR), str(PHASE01_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import solver_adapters  # noqa: E402,F401  (inserts the repo paths on import)
