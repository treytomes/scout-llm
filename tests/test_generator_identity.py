"""#35: compare actual offline client requests, not just saved row counts."""
from hashlib import sha256
import json
import random
import sys

import datasets as hf
import pytest

from corpus.local_files import tree_digest
from tests.test_ollama_generators import generator, DIALOGUE

pytestmark = pytest.mark.parametrize('generator', ['scout', 'friction'], indirect=True)
FILE = 'generator-provenance.json'


def target(n):
    sys.argv[sys.argv.index('-n') + 1] = str(n)


def seeds(g):
    return g.FRICTION_SEEDS if hasattr(g, 'FRICTION_SEEDS') else g.SITUATION_SEEDS


def test_missing_middle(generator):
    g = generator
    target(3)
    chat = g.OllamaClient.return_value.chat
    chat.side_effect = [DIALOGUE, '', DIALOGUE, DIALOGUE]
    g.main()
    calls = chat.call_args_list.copy()
    assert len(calls) == 3 and len({c.args[1] for c in calls}) == 3
    g.main()
    assert chat.call_count == 4 and chat.call_args == calls[1]
    doc = json.loads((g.OUTPUT_DIR / FILE).read_text())
    order = list(range(len(seeds(g))))
    random.Random(42).shuffle(order)
    assert [b['index'] for b in doc['bindings']] == [order[0], order[2], order[1]]
    assert [b['ordinal'] for b in doc['bindings']] == [0, 1, 2]
    before = tree_digest(g.OUTPUT_DIR)
    g.main()
    assert chat.call_count == 4 and tree_digest(g.OUTPUT_DIR) == before


def test_cycles_temperature_and_shrink(generator):
    g = generator
    del sys.argv[-2:]
    seeds(g)[:] = ['same', 'same', 'other']
    chat = g.OllamaClient.return_value.chat
    chat.side_effect = [DIALOGUE, '', DIALOGUE, DIALOGUE, DIALOGUE, DIALOGUE, DIALOGUE, DIALOGUE]
    target(4)
    g.main()
    assert chat.call_count == 4
    target(2)
    g.main()
    assert chat.call_count == 5 and chat.call_args == chat.call_args_list[1]
    target(7)
    g.main()
    assert chat.call_count == 8
    pairs = list(chat.call_args_list)
    del pairs[4]
    t = random.Random(42)
    values, weights = (([.75,.85,.95],[.3,.5,.2]) if hasattr(g,'FRICTION_SEEDS') else
                       ([.7,.85,1.],[.25,.5,.25]))
    assert [c.args[2] for c in pairs] == [t.choices(values, weights=weights)[0] for _ in range(7)]
    bindings = json.loads((g.OUTPUT_DIR / FILE).read_text())['bindings']
    assert len({(b['cycle'], b['index']) for b in bindings}) == len(bindings) == 7
    assert len(hf.load_from_disk(g.OUTPUT_DIR)['train']) == 7


@pytest.mark.parametrize('change', ['model','system','template','seeds','seed','temperature','missing','malformed',
                                    'swap','duplicate','output','request','temp','ordinal','digest','extra'])
def test_conflict_precedes_calls(generator, change, monkeypatch, tmp_path, capsys):
    g = generator
    seeds(g)[:] = ['equal', 'equal']
    g.main()
    path = g.OUTPUT_DIR / FILE
    doc = json.loads(path.read_text())
    bindings = doc['bindings']
    if change == 'model':
        sys.argv[sys.argv.index('--model')+1] = 'changed'
    elif change == 'system':
        monkeypatch.setattr(g, 'SYSTEM_PROMPT', 'changed')
    elif change == 'template':
        monkeypatch.setattr(g, 'REQUEST_TEMPLATE', 'changed {situation}')
    elif change == 'seeds':
        seeds(g).append('added')
    elif change == 'seed':
        sys.argv.extend(['--seed','8'])
    elif change == 'temperature':
        sys.argv[-1] = '0.75'
    elif change == 'missing':
        path.unlink()
    elif change == 'malformed':
        path.write_text('{broken')
    else:
        if change == 'swap':
            bindings.reverse()
        elif change == 'duplicate':
            bindings[1] = dict(bindings[0], ordinal=1)
        elif change == 'digest':
            doc['bindings_sha256'] = '0'*64
        else:
            key = {'output':'output_sha256','request':'request_sha256','temp':'temperature',
                   'ordinal':'ordinal','extra':'unexpected'}[change]
            bindings[0][key] = 3
        if change != 'digest':
            doc['bindings_sha256'] = sha256(json.dumps(bindings, sort_keys=True, ensure_ascii=False,
                                                        separators=(',', ':')).encode()).hexdigest()
        path.write_text(json.dumps(doc, sort_keys=True, separators=(',', ':')))
    before = tree_digest(tmp_path)
    g.OllamaClient.reset_mock()
    target(3)
    with pytest.raises(SystemExit) as exc:
        g.main()
    assert exc.value.code and str(tmp_path) in capsys.readouterr().err
    g.OllamaClient.return_value.chat.assert_not_called()
    assert tree_digest(tmp_path) == before


@pytest.mark.parametrize('flat', [True, False])
def test_unbound_refused(generator, flat, tmp_path):
    g = generator
    data = hf.Dataset.from_dict({'text': ['historical']})
    (data if flat else hf.DatasetDict(train=data)).save_to_disk(g.OUTPUT_DIR)
    before = tree_digest(tmp_path)
    with pytest.raises(SystemExit):
        g.main()
    assert tree_digest(tmp_path) == before
    g.OllamaClient.return_value.chat.assert_not_called()


def test_shrink_with_hole_and_distinct_rows(generator):
    g = generator
    chat = g.OllamaClient.return_value.chat
    a, b, c = [DIALOGUE.replace('She shared.', label) for label in ('First answer.', 'Second answer.', 'Third answer.')]
    chat.side_effect = [a, '', c, b]
    target(3)
    g.main()
    target(2)
    g.main()
    assert chat.call_count == 4 and chat.call_args == chat.call_args_list[1]
    raw = hf.load_from_disk(g.OUTPUT_DIR)['train']
    assert raw.column_names == ['text']
    assert list(raw['text']) == [g.normalize_dialogue(text) for text in (a, c, b)]
    prior = tree_digest(g.OUTPUT_DIR)
    target(3)
    g.main()
    assert chat.call_count == 4 and tree_digest(g.OUTPUT_DIR) == prior


def test_dry_run_never_reads_or_publishes_evidence(generator, tmp_path):
    g = generator
    g.OUTPUT_DIR.mkdir()
    (g.OUTPUT_DIR / FILE).write_bytes(b'invalid')
    before = tree_digest(tmp_path)
    sys.argv.append('--dry-run')
    g.main()
    assert g.OllamaClient.return_value.chat.call_count == 2
    assert tree_digest(tmp_path) == before
