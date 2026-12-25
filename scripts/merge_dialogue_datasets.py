"""Build a named, immutable blend; never prepare either source in place."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/server'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', help='Distinct registered ScoutDialogueNormalizer dataset name')
    parser.add_argument('--confirm-originals', action='store_true', help='I verified both original source inventories')
    parser.add_argument('--dry-run', action='store_true', help='Validate and preview without publishing')
    parser.add_argument('--no-pipeline', action='store_true', help='Build a raw-only version')
    parser.add_argument('--seed', type=int, default=42, help='Deterministic split-local ordering seed (default 42)')
    args = parser.parse_args()
    try:
        from corpus.dialogue_merge import publish
        print(publish(args.destination, args.seed, dry_run=args.dry_run,
                      raw_only=args.no_pipeline, confirmed=args.confirm_originals))
    except Exception as exc:
        print(f'Merge refused: {exc}. Verify originals and local dependencies; '
              'choose a fresh registered destination for any changed or incomplete version.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
