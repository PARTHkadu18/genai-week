"""Entry point to run the researcher A2A service in its own terminal."""

from __future__ import annotations

import os

import uvicorn
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    host = os.getenv("RESEARCHER_HOST", "127.0.0.1")
    port = int(os.getenv("RESEARCHER_PORT", "8001"))
    uvicorn.run("researcher_service.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
