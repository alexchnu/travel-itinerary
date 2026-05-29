#!/usr/bin/env python
"""Start the FastAPI web service."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "src.service:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
