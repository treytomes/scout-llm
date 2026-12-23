"""Exercise the actual entry points without starting inference or loading data."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('script', [
    'scripts/generate_scout_dialogue.py', 'scripts/generate_friction_dialogue.py',
    'src/generate_tinystories_dialogue.py', 'scripts/voice_calibration_train.py',
    'src/conversation/claude_speaker.py',
])
def test_local_model_help(script, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / script), '--help'],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    for flag in ('--model', '--timeout', '--ollama-url'):
        assert flag in result.stdout.split(), result.stdout
    for obsolete in ('bedrock', '--profile', '--model-id'):
        assert obsolete not in result.stdout.lower()
