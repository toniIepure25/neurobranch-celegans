"""Make the repository's ``src`` layout importable when running pytest.

This worktree is often exercised without reinstalling the editable package, so
the checked-out source must take precedence over any globally installed copy.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
