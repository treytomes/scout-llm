"""Prepare a protected Phase 1 start, or explicitly activate the prepared pair."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src' / 'server'))

import config
from ai_clients.tokenizer import load_tokenizer
from train.publication import activate, prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--activate', action='store_true', help='replace unchanged Phase 0 latest with verified start')
    args = parser.parse_args(argv)
    tokenizer = load_tokenizer()
    if args.activate:
        activate(config.CHECKPOINT_DIR, tokenizer)
        print('Activated Phase 1. Start training with reset_optimizer=True.')
    else:
        prepare(config.CHECKPOINT_DIR, tokenizer)
        print('Prepared phase0_reference.pt and phase1_start.pt. latest.pt is unchanged.')
        print('To activate: python scripts/phase_transition.py --activate')


if __name__ == '__main__':
    main()
