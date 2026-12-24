"""Create an immutable frozen export; never replace resumable training files."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'server'))

from train.development import Development


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='latest.pt', help='latest.pt or export:<generation>')
    args = parser.parse_args(argv)
    operation = Development(args.source)
    try:
        with operation:
            generation = operation.freeze()
            print(f'Source: {args.source}; frozen export:{generation}. Select it explicitly for LoRA dreams.')
            return generation
    except Exception as exc:
        committed = f' Already published export:{operation.generation}.' if operation.generation else ''
        parser.error(f'Freeze failed for {args.source}: {exc}.{committed}')


if __name__ == '__main__':
    main()
