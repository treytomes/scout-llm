"""Check the merged coverage.py line counts without rounding percentages."""
import json
from pathlib import Path
import sys


def invalid_constant(value):
    raise ValueError(f'Invalid JSON constant: {value}')


def main(path):
    try:
        report = json.loads(path.read_text(encoding='utf-8'), parse_constant=invalid_constant)
        totals = report['totals']
        covered = totals['covered_lines']
        total = totals['num_statements']
        if type(covered) is not int or type(total) is not int:
            raise ValueError('line counts must be integers')
        if total <= 0 or not 0 <= covered <= total:
            raise ValueError(f'invalid line counts: {covered}/{total}')
    except (OSError, ValueError, TypeError, KeyError) as exc:
        sys.exit(f'Coverage FAIL: cannot use {path}: {exc}')

    required = (4 * total + 4) // 5  # ceil(80% of statements)
    gap = max(0, required - covered)
    status = 'FAIL' if gap else 'PASS'
    print(f'Coverage {status}: {covered}/{total} lines; minimum 80% ({required}); shortfall {gap}.')
    return int(gap > 0)


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1])))
