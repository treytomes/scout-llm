"""Serialized Ollama chat for Scout's Linux command-line workflows."""
import argparse
import ctypes
from dataclasses import dataclass
import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
import time
from urllib.parse import urlsplit

import requests

LOCK_PATH = Path('/home/trey/.cache/scout-llm/ollama.lock')
DEFAULT_URL = 'http://127.0.0.1:11434'
MISSING_MODEL = 'Specify a nonblank --model or SCOUT_OLLAMA_MODEL for Ollama'
DEADLINE = 'Ollama request deadline exceeded'


class OllamaError(RuntimeError):
    """An operational failure, safe to report without printing a prompt."""


@dataclass(frozen=True)
class OllamaOptions:
    model: str | None
    url: str
    timeout: float


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError('expected finite positive seconds')
    return seconds


def add_ollama_args(parser):
    group = parser.add_argument_group('Local Ollama')
    group.add_argument('--model', help='Installed model name (or SCOUT_OLLAMA_MODEL)')
    group.add_argument('--ollama-url', help=f'Base URL (SCOUT_OLLAMA_URL or {DEFAULT_URL})')
    group.add_argument('--timeout', type=positive_seconds, default=600,
                       help='Total seconds per call including lock wait and cold load (default: 600)')


def resolve_options(args, require_model=True):
    model = args.model if args.model is not None else os.getenv('SCOUT_OLLAMA_MODEL')
    if model is not None:
        model = model.strip()
    if model == '' or (require_model and model is None):
        raise ValueError(MISSING_MODEL)
    url = args.ollama_url if args.ollama_url is not None else os.getenv('SCOUT_OLLAMA_URL', DEFAULT_URL)
    url = url.strip().rstrip('/')
    parts = urlsplit(url)
    if (parts.scheme not in ('http', 'https') or not parts.hostname or parts.port == 0
            or parts.query or parts.fragment or any(c.isspace() for c in url)):
        raise ValueError('Invalid Ollama base URL; use --ollama-url http://host:port')
    return OllamaOptions(model, url, args.timeout)


def _post(url, payload, remaining):
    try:
        response = requests.post(url + '/api/chat', json=payload, timeout=remaining,
                                 allow_redirects=False)
        response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise OllamaError(f'Ollama HTTP {response.status_code}')
    except requests.HTTPError as exc:
        raise OllamaError(f'Ollama HTTP failure: {exc}') from exc
    except requests.RequestException as exc:
        raise OllamaError(f'Ollama network failure: {exc}') from exc
    try:
        text = response.json()['message']['content']
        if not isinstance(text, str):
            raise TypeError
    except (ValueError, KeyError, TypeError) as exc:
        raise OllamaError('Ollama malformed response: expected message.content text') from exc
    if not text.strip():
        raise OllamaError('Ollama empty response')
    return text.strip()


def _transport(owner, result, url, payload, deadline):
    # Linux PR_SET_PDEATHSIG. Check for a death between fork and prctl, too.
    # The forked child also inherits the locked file description. Neither side
    # explicitly unlocks it: the kernel releases it only after BOTH close it.
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != owner:
        raise RuntimeError('Cannot supervise Ollama transport')
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise OllamaError(DEADLINE)
        outcome = (True, _post(url, payload, remaining))
    except OllamaError as exc:
        outcome = (False, str(exc))
    json.dump(outcome, result)
    result.flush()


def _request(url, payload, deadline):
    # A private temporary file avoids blocking on a partial pipe read or a full
    # pipe while waiting for the helper to exit. Only read after successful exit.
    with tempfile.TemporaryFile(mode='w+', encoding='utf-8') as result:
        worker = multiprocessing.get_context('fork').Process(
            target=_transport, args=(os.getpid(), result, url, payload, deadline))
        try:
            worker.start()
            while worker.exitcode is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise OllamaError(DEADLINE)
                worker.join(min(remaining, 3600))
            if time.monotonic() >= deadline:
                raise OllamaError(DEADLINE)
            if worker.exitcode:
                raise OllamaError('Ollama transport helper failed')
            result.seek(0)
            success, text = json.load(result)
            if time.monotonic() >= deadline:
                raise OllamaError(DEADLINE)
            if not success:
                raise OllamaError(text)
            return text
        finally:
            if worker.pid is not None:
                if worker.is_alive():
                    worker.kill()
                worker.join()
                worker.close()


class OllamaClient:
    def __init__(self, options: OllamaOptions):
        if not options.model or not options.model.strip():
            raise ValueError(MISSING_MODEL)
        self.options = options

    def chat(self, system: str, user: str, temperature: float, num_predict: int) -> str:
        deadline = time.monotonic() + self.options.timeout
        payload = {'model': self.options.model, 'stream': False,
                   'messages': [{'role': 'system', 'content': system},
                                {'role': 'user', 'content': user}],
                   'options': {'temperature': temperature, 'num_predict': num_predict}}
        try:
            LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOCK_PATH.open('a') as lock:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise OllamaError('Ollama lock timeout')
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(min(0.025, remaining))
                return _request(self.options.url, payload, deadline)
        except OSError as exc:
            raise OllamaError(f'Ollama lock or helper failure: {exc}') from exc
