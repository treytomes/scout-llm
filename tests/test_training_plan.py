"""#22 AC-4: exercise FastAPI validation and planning without a network client."""
import asyncio
import json

import datasets
import pytest
from fastapi import FastAPI

from corpus.models.dataset import Dataset
from corpus.models.packed_chunk_dataset import PackedChunkDataset
from routes import datasets as routes


class Tokenizer:
    eos_token_id = 9
    vocab_size = 10

    def __init__(self):
        self.calls = []

    def __len__(self):
        return self.vocab_size

    def encode(self, text, *, add_special_tokens, **kwargs):
        self.calls.append((text, add_special_tokens))
        return [int(c) for c in text]

    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [self.encode(item, **kwargs) for item in text]}
        return {"input_ids": self.encode(text, **kwargs)}


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(Dataset, '_root', tmp_path)
    (tmp_path / 'fixture' / 'normalized').mkdir(parents=True)
    registry = tmp_path / 'datasets.json'
    registry.write_text(json.dumps({'fixture': {'normalizer': 'TinyStoriesNormalizer'}}))
    monkeypatch.setattr(routes.repo, '_dataset_file', registry)
    tokenizer = Tokenizer()
    monkeypatch.setattr(routes, 'load_tokenizer', lambda: tokenizer)
    splits = datasets.DatasetDict({
        'train': datasets.Dataset.from_dict({'chunk': ['10234', '59']}),
        'validation': datasets.Dataset.from_dict({'chunk': ['6']}),
    })
    monkeypatch.setattr(datasets, 'load_from_disk', lambda path: splits)
    return splits, tokenizer


def request(name='fixture', preview=False, **params):
    app = FastAPI()
    app.include_router(routes.api_router)
    endpoint = 'preview' if preview else 'training_plan'
    scope = {
        'type': 'http', 'method': 'GET' if preview else 'POST',
        'path': f'/api/datasets/{name}/{endpoint}',
        'headers': [(b'content-type', b'application/json')],
        'query_string': f"split_name={params['split_name']}".encode() if preview else b'',
    }
    messages = []

    async def receive():
        body = {'block_size': 4, 'batch_size': 2, **params}
        return {'type': 'http.request', 'body': json.dumps(body).encode()}

    async def send(message):
        messages.append(message)

    asyncio.run(app(scope, receive, send))
    return messages[0]['status'], json.loads(messages[1]['body'])


@pytest.mark.parametrize('split, raw, samples, targets, ignored, steps', [
    ('train', 7, 3, 6, 3, 2),  # real zero, virtual EOS, existing EOS, partial batch
    ('validation', 1, 1, 1, 2, 1),
])
def test_plan_matches_full_pass(corpus, split, raw, samples, targets, ignored, steps):
    splits, tokenizer = corpus
    status, data = request(split_name=split)
    assert status == 200
    assert data == {
        'dataset': 'fixture', 'split': split, 'total_tokens': raw, 'vocab_size': 10,
        'sequence_length': 4, 'batch_size': 2, 'tokens_per_step': 8,
        'training_samples': samples, 'steps_per_epoch': steps,
        'valid_targets': targets, 'ignored_labels': ignored,
    }
    assert tokenizer.calls == [(text, False) for text in splits[split]['chunk']]
    rows = [{'tokens': list(map(int, text))} for text in splits[split]['chunk']]
    windows = PackedChunkDataset(rows, block_size=4, tokenizer=tokenizer, split=split)
    labels = [label for i in range(len(windows)) for label in windows[i]['labels'].tolist()]
    assert len(windows) == data['training_samples']
    assert labels.count(-100) == data['ignored_labels']
    assert len(labels) - labels.count(-100) == data['valid_targets']
    assert labels.count(0) == (1 if split == 'train' else 0)


@pytest.mark.parametrize('preview', [False, True])
@pytest.mark.parametrize('single', [False, True])
def test_missing_split_never_falls_back(corpus, monkeypatch, single, preview):
    splits, tokenizer = corpus
    if single:
        monkeypatch.setattr(datasets, 'load_from_disk', lambda path: splits['train'])
    status, data = request(preview=preview, split_name='missing')
    assert status == 422 and 'missing' in data['detail']
    assert not tokenizer.calls


@pytest.mark.parametrize('params', [
    {'block_size': 1}, {'block_size': 2.0}, {'block_size': '4'},
    {'batch_size': 0}, {'batch_size': -1}, {'batch_size': True}, {'batch_size': 1.5},
])
def test_invalid_sizes(corpus, params):
    status, data = request(**params)
    assert status == 422 and data['detail']
    assert not corpus[1].calls


@pytest.mark.parametrize('chunks', [[], ['', '9'], ['191']])
def test_ineligible_rows(corpus, chunks):
    corpus[0]['train'] = datasets.Dataset.from_dict({'chunk': chunks})
    status, data = request()
    assert status == 422 and data['detail']


def test_unregistered_normalizer(corpus):
    routes.repo._dataset_file.write_text(json.dumps({'fixture': {'normalizer': 'Unknown'}}))
    status, data = request()
    assert status == 422 and data['detail']


def test_missing_dataset(corpus):
    status, data = request(name='absent')
    assert status == 404 and data['detail']
