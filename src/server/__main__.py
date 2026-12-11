import argparse
from pathlib import Path

from dotenv import load_dotenv

from src.server.commands import freeze, serve
from src.server.settings import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run revision-pinned vLLM model services")
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze", help="Resolve model commits into a new lock file")
    freeze_parser.add_argument("--config", type=Path, default=Path("configs/serving.json"))
    serve_parser = commands.add_parser("serve", help="Run one native vLLM server in the foreground")
    serve_parser.add_argument("--config", type=Path, default=Path("configs/serving.json"))
    serve_parser.add_argument("--model", required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    load_dotenv(settings.root / ".env")
    if args.command == "freeze":
        freeze(settings)
    elif args.model not in settings.models:
        parser.error(f"Unknown model key: {args.model}; choose from {', '.join(settings.models)}")
    else:
        serve(settings, args.model)


if __name__ == "__main__":
    main()
