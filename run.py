"""Cross-platform Python launcher for FastAPI backend + Streamlit frontend."""

import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from app.db.seed_db import seed_database


ROOT = Path(__file__).resolve().parent


def wait_for_backend(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"FastAPI backend did not become healthy at {url}")


def main() -> int:
    os.chdir(ROOT)
    seed_database()

    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=str(ROOT),
    )

    def shutdown_handler(*_args) -> None:
        if backend_proc.poll() is None:
            backend_proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    try:
        wait_for_backend("http://127.0.0.1:8000/health")
        port = os.getenv("PORT", "8501")
        env = os.environ.copy()
        env["BACKEND_URL"] = "http://127.0.0.1:8000"
        print("=" * 60, flush=True)
        print("FastAPI Docs        : http://127.0.0.1:8000/docs", flush=True)
        print(f"Streamlit Dashboard : http://localhost:{port}", flush=True)
        print("=" * 60, flush=True)

        frontend_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "frontend/streamlit_app.py",
                "--server.port",
                port,
                "--server.address",
                "0.0.0.0",
                "--server.headless",
                "true",
                "--server.enableCORS",
                "false",
                "--server.enableXsrfProtection",
                "false",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=str(ROOT),
            env=env,
        )
        return frontend_proc.wait()
    finally:
        if backend_proc.poll() is None:
            backend_proc.terminate()
            backend_proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
