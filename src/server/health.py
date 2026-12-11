import argparse
import urllib.error
import urllib.request
from pathlib import Path

from src.server.settings import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a configured vLLM service")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    port = settings.models[args.model].port
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=args.timeout) as response:
            if response.status != 200:
                raise SystemExit(1)
    except (urllib.error.URLError, TimeoutError):
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
