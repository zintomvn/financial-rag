"""Run a new five-run paired experiment against the configured model host."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--treatment', choices=('bge', 'qwen', 'both'), default='both',
                        help='both measures E0, E1 and E2 in one session')
    parser.add_argument('--split', choices=('dev', 'test'), default='test')
    args = parser.parse_args()
    from src.workflow import main as workflow
    variants = {'bge': ['E1'], 'qwen': ['E2'], 'both': ['E1', 'E2']}[args.treatment]
    sys.argv = ['workflow', 'measure', '--variants', 'E0', *variants, '--samples', '200', '--split', args.split]
    workflow()


if __name__ == '__main__':
    main()
