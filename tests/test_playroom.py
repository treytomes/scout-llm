"""Check actual website routes without initializing datasets or models."""
import asyncio
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import APIRouter


ROOT = Path(__file__).resolve().parents[1] / 'src'
WEB = ROOT / 'web'


def offline_app():
    routes = SimpleNamespace()
    for name in ('datasets', 'tokenizer', 'training', 'chat', 'memory_search'):
        setattr(routes, name, SimpleNamespace(api_router=APIRouter(), view_router=APIRouter()))
    config = SimpleNamespace(WEB_DIR=WEB, LOGGER_NAME='offline.playroom')
    spec = importlib.util.spec_from_file_location('offline_site', ROOT / 'server/app.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, config=config, routes=routes):
        spec.loader.exec_module(module)
    return module.app


async def get(path):
    events = []

    async def send(message):
        events.append(message)

    sent = False

    async def receive():
        nonlocal sent
        if sent:
            await asyncio.Event().wait()
        sent = True
        return {'type': 'http.request', 'body': b''}

    await offline_app()({'type': 'http', 'method': 'GET', 'scheme': 'http', 'path': path,
                         'query_string': b'', 'headers': [], 'root_path': ''}, receive, send)
    assert events[0]['status'] == 200
    return b''.join(e.get('body', b'') for e in events)


@pytest.mark.parametrize('path,file', [('/', 'chat.html'), ('/control-panel/', 'index.html'),
                                       ('/playroom', 'playroom.html'), ('/playroom/', 'playroom.html')])
def test_page(path, file):
    assert asyncio.run(get(path)) == (WEB / file).read_bytes()


def test_navigation():
    assert asyncio.run(get('/static/nav.js')).count(b'href: "/playroom/"') == 1


@pytest.mark.parametrize('asset', ['playroom.css', 'playroom.mjs', 'room.mjs', 'pixels.mjs', 'camera.mjs'])
def test_playroom_assets(asset):
    assert asyncio.run(get('/static/' + asset)) == (WEB / asset).read_bytes()
