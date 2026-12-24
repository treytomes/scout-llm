"""Shared, local-only v1 export metadata. Lineage is evidence, not authentication."""
import math
import sys
import re

SCHEMA = 'scout-export-v1'
ID = re.compile('[0-9a-f]{32}')
DIGEST = re.compile('[0-9a-f]{64}')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def exact_keys(obj, keys):
    require(isinstance(obj, dict) and set(obj) == set(keys), f'Expected fields: {sorted(keys)}')


def identifier(value):
    require(isinstance(value, str) and ID.fullmatch(value), 'Invalid export or contribution ID')


def digest(value):
    require(isinstance(value, str) and DIGEST.fullmatch(value), 'Invalid SHA-256 digest')


def validate_contributions(records):
    require(isinstance(records, list) and records, 'Expected nonempty contributions')
    seen = set()
    for record in records:
        exact_keys(record, {'id', 'token_weight'})
        identifier(record['id'])
        require(record['id'] not in seen, 'Duplicate contribution')
        seen.add(record['id'])
        weight = record['token_weight']
        require(type(weight) is int and weight > 0, 'Invalid contribution weight')


def validate_lineage(m):
    require(isinstance(m, dict) and m.get('kind') in ('direct', 'frozen', 'lora'), 'Invalid kind')
    identifier(m.get('generation'))
    origin = m.get('origin')
    fields = {'latest_sha256', 'reference_sha256', 'start_sha256'}
    exact_keys(origin, fields | {'step'})
    for field in fields:
        digest(origin[field])
    require(type(origin['step']) is int and origin['step'] >= 0, 'Invalid origin step')
    parent = m.get('parent')
    require(isinstance(parent, dict), 'Missing parent')
    if parent.get('type') == 'training':
        exact_keys(parent, {'type', 'sha256'})
        require(m['kind'] != 'lora' and parent['sha256'] == origin['latest_sha256'], 'Invalid training parent')
    else:
        exact_keys(parent, {'type', 'generation', 'manifest_sha256'})
        identifier(parent['generation'])
        digest(parent['manifest_sha256'])
        require(parent['type'] == 'export' and parent['generation'] != m['generation'], 'Invalid export parent')
    if m['kind'] == 'lora':
        validate_contributions(m.get('contributions'))
    else:
        require('contributions' not in m, 'Unexpected contributions')


def validate_scale(rank, alpha):
    require(type(rank) is int and rank > 0, 'Invalid adapter rank')
    require(type(alpha) in (int, float) and 0 < alpha <= sys.float_info.max
            and math.isfinite(alpha), 'Invalid adapter alpha')
