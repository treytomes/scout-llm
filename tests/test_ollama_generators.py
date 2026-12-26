"""Offline generator workflows for #4 R-3. No model, downloads or project data writes."""
import importlib.util
import json
from pathlib import Path
import random
import sys
from unittest.mock import Mock

import pytest
from datasets import DatasetDict, load_from_disk

ROOT = Path(__file__).resolve().parents[1]
DIALOGUE = '\n'.join(['[Trey] What happened?', '[Scout] She shared.'] * 10)
NORMALIZED = DIALOGUE.replace('\n', '\n\n') + '\n</s>'


@pytest.fixture(params=['scout', 'friction', 'tinystories'])
def generator(request, monkeypatch, tmp_path):
    name = request.param
    directory = 'src' if name == 'tinystories' else 'scripts'
    path = ROOT / directory / f'generate_{name}_dialogue.py'
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.random = random.Random(42)
    module.time = Mock()
    module.OllamaClient = Mock()
    module.OllamaClient.return_value.chat.return_value = DIALOGUE
    argv = [path.name, '--model', 'fixture', '--timeout', '15', '-n', '2']
    if name == 'tinystories':
        module.console.width = 160
        module.load_from_disk = Mock(return_value=[{'chunk': 'first'}, {'chunk': 'second'}])
        argv.extend(['--output', str(tmp_path)])
    else:
        module.OUTPUT_DIR = tmp_path / 'raw'
        module.DATASETS_JSON = tmp_path / 'datasets.json'
        argv.extend(['--temperature', '0.61'])
    monkeypatch.setattr(sys, 'argv', argv)
    return module


def bind_fixture(g, rows, raw=None):
    """Bind known synthetic successes, never infer slots for real legacy data."""
    from corpus.generator_identity import binding, planned, write_evidence
    plan = g.generation_plan('fixture', 42, 0.61)
    bindings = [binding(plan, slot, i, rows[i]['text'])
                for i, slot in enumerate(planned(plan, len(rows)))]
    write_evidence(raw or g.OUTPUT_DIR, rows, plan, bindings)


@pytest.mark.parametrize('generator', ['scout', 'friction'], indirect=True)
def test_dataset_resume_checkpoint_registration(generator):
    g = generator
    g.save_dataset([{'text': 'original'}], g.OUTPUT_DIR)
    bind_fixture(g, [{'text': 'original'}])
    g.DATASETS_JSON.write_text('{"other": {}}')
    g.save_dataset = Mock(wraps=g.save_dataset)
    sys.argv[sys.argv.index('-n') + 1] = '12'
    g.main()
    chat = g.OllamaClient.return_value.chat
    assert chat.call_count == 11
    options, = g.OllamaClient.call_args.args
    assert (options.model, options.timeout) == ('fixture', 15)
    seeds = (g.FRICTION_SEEDS if hasattr(g, 'FRICTION_SEEDS') else g.SITUATION_SEEDS).copy()
    random.Random(42).shuffle(seeds)
    for call, seed in zip(chat.call_args_list, seeds[1:12], strict=True):
        assert call.args == (g.SYSTEM_PROMPT, f'Situation: {seed}\n\nGenerate the conversation now.', 0.61, 2000)
    assert g.save_dataset.call_count == 2  # checkpoint and final
    ds = load_from_disk(str(g.OUTPUT_DIR))
    assert isinstance(ds, DatasetDict) and list(ds) == ['train']
    assert ds['train'].column_names == ['text']
    assert list(ds['train']['text']) == ['original'] + [NORMALIZED] * 11
    registry = json.loads(g.DATASETS_JSON.read_text())
    assert registry['other'] == {}
    assert registry[g.DATASET_NAME]['normalizer'] == 'ScoutDialogueNormalizer'
    g.save_dataset.reset_mock()
    g.main()
    g.save_dataset.assert_not_called()
    assert chat.call_count == 11


@pytest.mark.parametrize('generator', ['scout', 'friction'], indirect=True)
def test_dry_run_generates_without_saving(generator, tmp_path, capsys):
    sys.argv.append('--dry-run')
    generator.main()
    assert generator.OllamaClient.return_value.chat.call_count == 2
    assert NORMALIZED in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def verified_story(g, directory, story):
    policy = g.provenance.Policy('fixture', g.SYSTEM_PROMPT, g.USER_PROMPT_TEMPLATE,
                                 (0.7, 0.85, 1.0), (0.3, 0.4, 0.3), 2000)
    body = DIALOGUE.replace('She shared.', 'Previous answer.')
    g.provenance.publish(directory, 0, story, policy, None, 0.85, body, lambda: story)
    return '# temperature=0.85\n\n' + body


@pytest.mark.parametrize('generator', ['tinystories'], indirect=True)
def test_story_skip_and_override(generator, tmp_path):
    g = generator
    first = tmp_path / 'dialogue_00000.txt'
    original = verified_story(g, tmp_path, 'first')
    g.random.choices = Mock(return_value=[0.85])
    g.main()
    g.random.choices.assert_called_once_with((0.7, 0.85, 1.0), weights=(0.3, 0.4, 0.3))
    chat = g.OllamaClient.return_value.chat
    chat.assert_called_once_with(g.SYSTEM_PROMPT, g.USER_PROMPT_TEMPLATE.format(story='second'), 0.85, 2000)
    assert first.read_text() == original
    expected = '# temperature=0.85\n\n' + DIALOGUE
    assert (tmp_path / 'dialogue_00001.txt').read_text() == expected
    sys.argv.append('--no-skip')
    g.main()
    assert chat.call_count == 3
    assert first.read_text() == expected
    assert len(list(tmp_path.glob('dialogue_*.txt'))) == 2
    assert len(list(tmp_path.glob('*.provenance.json'))) == 2
    assert original in [p.read_text() for p in (tmp_path / '.dialogue-backups').rglob('*.txt')]


def test_failed_generation_never_saves(generator, tmp_path, capsys):
    g = generator
    errors = ['malformed response', 'HTTP 503', 'network failure']
    results = [g.OllamaError(message) for message in errors] + ['', '[Trey] too short']
    g.OllamaClient.return_value.chat.side_effect = results
    if hasattr(g, 'OUTPUT_DIR'):
        sys.argv[sys.argv.index('-n') + 1] = str(len(results) + 1)  # one prior row
        g.save_dataset([{'text': 'original'}], g.OUTPUT_DIR)
        bind_fixture(g, [{'text': 'original'}])
        g.save_dataset = Mock()
    else:
        sys.argv[sys.argv.index('-n') + 1] = str(len(results))
        g.load_from_disk.return_value = [{'chunk': 'story'}] * len(results)
        sys.argv.append('--no-skip')
        original = verified_story(g, tmp_path, 'story')
        evidence = (tmp_path / 'dialogue_00000.provenance.json').read_bytes()
    g.main()
    assert g.OllamaClient.return_value.chat.call_count == len(results)
    output = capsys.readouterr().out
    if hasattr(g, 'OUTPUT_DIR'):
        for message in errors:
            assert message in output
    else:
        assert output.count('teacher request failed') == len(errors)
        assert all(message not in output for message in errors)
    if hasattr(g, 'OUTPUT_DIR'):
        g.save_dataset.assert_not_called()
        assert not g.DATASETS_JSON.exists()
    else:
        assert [p.read_text() for p in tmp_path.glob('dialogue_*.txt')] == [original]
        assert (tmp_path / 'dialogue_00000.provenance.json').read_bytes() == evidence
        assert len(list(tmp_path.glob('*.provenance.json'))) == 1


def test_chat_prompt(generator):
    g = generator
    client = Mock(spec=['chat'])
    client.chat.return_value = DIALOGUE
    assert g.generate_dialogue(client, 'fixture', 0.75) == DIALOGUE
    user = ('Story:\n\n---\nfixture\n---\n\nGenerate the conversation now.'
            if hasattr(g, 'USER_PROMPT_TEMPLATE') else 'Situation: fixture\n\nGenerate the conversation now.')
    client.chat.assert_called_once_with(g.SYSTEM_PROMPT, user, 0.75, 2000)


def test_reject_blank_model_before_generation(generator, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv('SCOUT_OLLAMA_MODEL', 'environment-model')
    sys.argv[sys.argv.index('--model') + 1] = '  '
    with pytest.raises(SystemExit) as error:
        generator.main()
    assert error.value.code == 2
    assert 'model' in capsys.readouterr().err.lower()
    generator.OllamaClient.assert_not_called()
    assert not list(tmp_path.iterdir())
