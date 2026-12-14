"""Run a new five-run paired experiment against the configured model host."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--treatment', choices=('bge', 'qwen'), default='bge')
    parser.add_argument('--split', choices=('dev', 'test'), default='test')
    args = parser.parse_args()
    from src.workflow import main as workflow
    variant = 'E1' if args.treatment == 'bge' else 'E2'
    sys.argv = ['workflow', 'measure', '--variants', 'E0', variant, '--samples', '200', '--split', args.split]
    workflow()


if __name__ == '__main__':
    main()
