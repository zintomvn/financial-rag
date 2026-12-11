import argparse
import json
from pathlib import Path

from src.experiments.generation_replay import replay_generation
from src.experiments.replay import replay


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute experiment results without model services or API keys")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--results", type=Path)
    source.add_argument("--generation", type=Path)
    args = parser.parse_args()
    result = replay(args.results) if args.results else replay_generation(args.generation)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
