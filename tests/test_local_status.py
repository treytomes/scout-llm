"""Run the status CLI against a temporary project, never the live training logs."""
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'src/monitoring/check_scout_status.py'


@pytest.fixture
def status(tmp_path):
    script = tmp_path / 'src/monitoring' / SCRIPT.name
    script.parent.mkdir(parents=True)
    script.write_bytes(SCRIPT.read_bytes())

    def run():
        # Isolate sys.path, environment and site packages. Only local files needed.
        result = subprocess.run([sys.executable, '-I', '-S', str(script)], cwd=tmp_path,
                                capture_output=True, text=True, env={}, timeout=10)
        assert result.returncode == 0, result.stderr
        assert 'Scout Status Check' in result.stdout
        assert not any(word in result.stdout.lower() for word in ('aws', 'token', 'costs'))
        return result.stdout
    return run


def test_local_metrics_and_progress(tmp_path, status):
    logs = tmp_path / 'data/training_log'
    logs.mkdir(parents=True)
    header = 'step,loss,avg_loss,val_loss\n'
    (logs / 'training_001.csv').write_text(header + '10,9,9,9\n')
    (logs / 'training_002.csv').write_text(header + '11,8,8,8\n12,1.2,2.34567,3.4\n')
    corpus = tmp_path / 'data/corpus/tinystories_dialogue'
    corpus.mkdir(parents=True)
    for name in ('dialogue_00001.txt', 'dialogue_00002.txt', 'notes.txt'):
        (corpus / name).touch()
    output = ' '.join(status().split())
    assert 'Step: 12 Loss: 1.2000 Avg Loss: 2.3457 Val Loss: 3.4000' in output
    assert 'Progress: 2/1000 (0.2%)' in output


def test_no_local_data(tmp_path, status):
    assert 'No active log found' in status()
    logs = tmp_path / 'data/training_log'
    logs.mkdir(parents=True)
    (logs / 'training_empty.csv').write_text('step,loss\n')
    (tmp_path / 'data/corpus/tinystories_dialogue').mkdir(parents=True)
    output = status()
    assert 'No active log found' in output
    assert 'Dialogue Generation' not in output
