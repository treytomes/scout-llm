"""Compare bounded buffers in independent processes, not absolute RSS thresholds."""
import json
import os
from pathlib import Path
import subprocess
import sys


def measure(count, folder):
    import resource
    from time import perf_counter
    import datasets
    from corpus.bounded import write_splits
    from corpus.normalizers.daily_dialog_normalizer import DailyDialogNormalizer

    def interleaved():
        for turn in range(4):
            for index in range(count):
                yield {'dialog_id': index, 'utterance': f'Example number {index:06d} turn {turn}.'}

    begin = perf_counter()
    norm = DailyDialogNormalizer()
    features = datasets.Features({k: datasets.Value('string') for k in ('source', 'chunk')})
    peaks = write_splits(folder, {'train': norm.iter_rows(interleaved())}, features)
    output = datasets.load_from_disk(folder)['train']
    assert len(output) == count == peaks.rows
    for i, row in enumerate(output):
        assert all(f'Example number {i:06d} turn {j}.' in row['chunk'] for j in range(4))
    print(json.dumps(dict(groups=count, peak_groups=norm.peak_active_groups,
                          peak_rows=peaks.max_records, peak_bytes=peaks.max_bytes,
                          elapsed=perf_counter()-begin,
                          output_bytes=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()),
                          rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


def test_bounded_scaling(tmp_path):
    env = dict(os.environ, HF_DATASETS_OFFLINE='1', HF_HUB_OFFLINE='1',
               HF_DATASETS_DISABLE_PROGRESS_BARS='1',
               PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src/server'))
    results = []
    for count in (200, 2000):
        folder = tmp_path / str(count)
        folder.mkdir()
        output = subprocess.check_output([sys.executable, __file__, str(count), str(folder)],
                                         env=env, text=True, timeout=90)
        sample = json.loads(output.strip().splitlines()[-1])
        print(sample)
        assert sample['groups'] == count and sample['peak_groups'] == 1
        assert sample['peak_rows'] == 64 and 0 < sample['peak_bytes'] <= 1048576
        results.append(sample)
    assert results[0]['peak_bytes'] == results[1]['peak_bytes']


if __name__ == '__main__':
    measure(int(sys.argv[1]), Path(sys.argv[2]))
