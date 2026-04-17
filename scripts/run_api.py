#!/usr/bin/env python
"""Start the EKYCense API server."""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path
_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))


def main() -> None:
    import uvicorn

    uvicorn.run(
        "apps.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=[str(_root)],
    )


if __name__ == "__main__":
    main()
