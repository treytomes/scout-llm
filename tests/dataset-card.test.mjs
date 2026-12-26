// Separate offline browser lane: node --test tests/dataset-card.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const source = readFileSync(new URL('../src/web/dataset-card.js', import.meta.url), 'utf8');
const raw = { downloaded: true };
const normalized = { ...raw, normalized: true };
const ready = { ...normalized, tokenized: true };
function status(operation = null, state = 'idle', availability = {}) {
  return {
    name: 'demo', downloaded: false, normalized: false, tokenized: false,
    downloaded_bytes: 0, total_bytes: 0, operation, state, job_id: operation ? 'A' : null,
    downloading: operation === 'download' && ['starting', 'running'].includes(state),
    complete: state === 'complete', error: state === 'failed' ? 'Check disk space' : null,
    ...availability,
  };
}
const started = operation => ({ status: 'started', operation, job_id: 'A' });

function browser() {
  let Card, now = 0, serial = 0;
  const timers = new Map(), calls = [];
  function schedule(fn, delay, repeat = false) {
    timers.set(++serial, { fn, at: now + delay, repeat, delay });
    return serial;
  }
  async function advance(ms) {
    const end = now + ms;
    for (;;) {
      const next = [...timers].sort((a, b) => a[1].at - b[1].at)[0];
      if (!next || next[1].at > end) break;
      const [id, timer] = next;
      now = timer.at;
      if (timer.repeat) timer.at += timer.delay;
      else timers.delete(id);
      timer.fn();
      await flush();
    }
    now = end;
  }
  class Element {
    getAttribute(name) { return name === 'name' ? 'demo' : null; }
    set innerHTML(html) {
      this.elements = new Map();
      for (const [, tag, attrs] of html.matchAll(/<(\w+)([^>]*)>/g)) {
        const cls = attrs.match(/class="([\w-]+)/)?.[1];
        this.elements.set(cls ? `.${cls}` : tag, {
          disabled: false, hidden: /\bhidden\b/.test(attrs), textContent: '',
          style: { display: attrs.includes('display:none') ? 'none' : '' },
          addEventListener(type, fn) { this[type] = fn; },
        });
      }
    }
    querySelector(selector) { return this.elements.get(selector); }
  }
  vm.runInNewContext(source, {
    HTMLElement: Element, customElements: { define(name, ctor) {
      assert.equal(name, 'dataset-card'); Card = ctor;
    } }, AbortController,
    setTimeout: schedule, setInterval: (fn, ms) => schedule(fn, ms, true),
    clearTimeout: id => timers.delete(id), clearInterval: id => timers.delete(id),
    // Permit late replies even after abort, to exercise stale-result guards.
    fetch: (url, { method = 'GET', signal } = {}) => new Promise((resolve, reject) => {
      calls.push({ url, method, signal, reject, async reply(data, code = 200) {
        this.done = true;
        resolve({ ok: code >= 200 && code < 300, status: code, json: async () => {
          if (data instanceof Error) throw data;
          return data;
        } });
        await flush();
      } });
    }),
  });
  const card = new Card();
  card.connectedCallback();
  const el = name => card.querySelector(`.${name}`);
  const text = () => el('status').textContent;
  const last = () => calls.at(-1);
  const writes = () => calls.filter(c => c.method !== 'GET').length;
  function click(name) {
    const button = el(name);
    assert.ok(button && !button.hidden && button.style.display !== 'none' && !button.disabled, name);
    button.click();
  }
  function locked() {
    for (const name of ['download', 'normalize', 'renormalize', 'tokenize', 'delete']) {
      assert.equal(el(name).disabled, true, name);
    }
    assert.doesNotMatch(text(), /ready|complete|success/i);
  }
  function stopped() {
    assert.equal(timers.size, 0, 'outstanding timers');
    assert.equal(calls.filter(c => !c.done && !c.signal?.aborted).length, 0, 'outstanding requests');
  }
  async function poll() {
    assert.equal(timers.size, 1);
    const count = calls.length;
    await advance([...timers.values()][0].at - now);
    assert.equal(calls.length, count + 1);
    assert.equal(last().method, 'GET');
    assert.match(last().url, /^\/api\/datasets\/demo\/(status|progress)$/);
    return last();
  }
  return { card, el, text, last, writes, calls, click, locked, stopped, advance, poll };
}

for (const [op, button, prior, result] of [
  ['download', 'download', {}, normalized], ['normalize', 'normalize', raw, normalized],
  ['normalize', 'renormalize', ready, normalized], ['tokenize', 'tokenize', normalized, ready],
]) {
  for (const terminal of ['complete', 'failed']) {
    test(`${button}: ${terminal} follows identity, not availability`, async () => {
      const b = browser();
      await b.last().reply(status(null, 'idle', prior));
      b.click(button);
      assert.equal(b.last().url, `/api/datasets/demo/${op}`);
      assert.equal(b.last().method, 'POST');
      b.locked();
      b.el(button).click(); // even a duplicate dispatched event must not write twice
      assert.equal(b.writes(), 1);
      await b.last().reply(started(op));
      for (const state of ['starting', 'running']) {
        const request = await b.poll();
        const count = b.calls.length;
        await b.advance(20000);
        assert.equal(b.calls.length, count, 'no overlapping requests');
        await request.reply(status(op, state, prior));
        b.locked();
      }
      await (await b.poll()).reply(status(op, terminal, terminal === 'failed' ? prior : result));
      b.stopped();
      assert.equal(b.writes(), 1);
      if (terminal === 'failed') {
        assert.match(b.text(), /Check disk space/);
        assert.equal(b.el(button).disabled, false);
        assert.equal(b.el('preview').disabled, !prior.downloaded);
        if (prior.tokenized) assert.match(b.el('pipeline-status').textContent, /tokenized ✓/);
      } else {
        assert.match(b.text(), /complete/i);
        assert.equal(b.el('delete').disabled, false);
        assert.equal(b.el('tokenize').style.display === 'none', !!result.tokenized);
        assert.equal(b.el('renormalize').disabled, false);
      }
    });
  }
}

for (const op of ['download', 'normalize', 'tokenize']) {
  test(`reload attaches to external ${op} despite prior readiness`, async () => {
    const b = browser();
    await b.last().reply(status(op, 'running', ready));
    b.locked();
    await (await b.poll()).reply(status(op, 'failed', ready));
    b.stopped();
    assert.match(b.text(), /Check disk space/);
    assert.equal(b.writes(), 0);
  });
}

for (const [label, body, code] of [
  ['rejected', {}, 409], ['server failure', { job_id: 'A' }, 500],
  ['wrong action', started('normalize')], ['missing ID', { ...started('download'), job_id: '' }],
  ['bad acknowledgment', { ...started('download'), status: 'ok' }], ['invalid JSON', new SyntaxError()],
]) {
  test(`POST ${label}: explicit refresh before retry`, async () => {
    const b = browser();
    await b.last().reply(status()); b.click('download');
    await b.last().reply(body, code);
    b.stopped(); b.locked();
    b.click('refresh');
    assert.equal(b.last().method, 'GET');
    await b.last().reply(status()); b.stopped();
    assert.equal(b.writes(), 1);
    b.click('download'); assert.equal(b.writes(), 2);
    await b.last().reply(started('download'));
    await (await b.poll()).reply(status('download', 'complete', normalized)); b.stopped();
  });
}

const complete = status('normalize', 'complete', normalized);
for (const [label, body, code] of [
  ['lost', status()], ['replaced', { ...complete, job_id: 'B' }],
  ['operation changed', status('tokenize', 'complete', ready)], ['HTTP', complete, 503],
  ['invalid JSON', new SyntaxError()], ['null', null], ['wrong dataset', { ...complete, name: 'other' }],
  ['invalid state', { ...complete, state: 'done' }], ['bad flag', { ...complete, downloaded: 1 }],
  ['inconsistent', { ...complete, complete: false }], ['bad bytes', { ...complete, total_bytes: -1 }],
  ['missing diagnostic', { ...status('normalize', 'failed'), error: null }], ['network'],
]) {
  test(`poll ${label}: stop without success, explicitly reattach`, async () => {
    const b = browser();
    await b.last().reply(status(null, 'idle', raw)); b.click('normalize');
    await b.last().reply(started('normalize'));
    const request = await b.poll();
    if (body === undefined) { request.done = true; request.reject(new Error()); await flush(); }
    else await request.reply(body, code);
    b.stopped(); b.locked();
    assert.match(b.text(), /refresh/i);
    b.click('refresh');
    await b.last().reply(status('normalize', 'running', raw));
    await (await b.poll()).reply(complete); b.stopped();
    assert.equal(b.writes(), 1);
  });
}

for (const phase of ['initial', 'POST', 'poll', 'body', 'DELETE']) {
  test(`${phase}: bound request at 30s and ignore late reply`, async () => {
    const b = browser();
    if (phase === 'POST' || phase === 'DELETE') {
      await b.last().reply(status(null, 'idle', raw));
      b.click(phase === 'POST' ? 'normalize' : 'delete');
    } else if (phase === 'poll') {
      await b.last().reply(status('normalize', 'running', raw)); await b.poll();
    }
    const late = b.last();
    let release;
    if (phase === 'body') await late.reply(new Promise(resolve => { release = resolve; }));
    await b.advance(29999); assert.ok(!late.signal?.aborted);
    await b.advance(1); b.stopped(); b.locked(); assert.equal(late.signal.aborted, true);
    b.click('refresh'); await b.last().reply(status());
    const before = b.text();
    if (release) { release(complete); await flush(); }
    else await late.reply(phase === 'POST' ? started('normalize') : phase === 'DELETE' ? { status: 'ok' } : complete);
    assert.equal(b.text(), before); b.stopped();
  });
}

for (const phase of ['scheduled', 'in flight']) {
  test(`disconnect ${phase} and reconnect`, async () => {
    const b = browser();
    await b.last().reply(status('download', 'running'));
    const late = phase === 'scheduled' ? null : await b.poll();
    b.card.disconnectedCallback(); b.stopped();
    await b.advance(60000); b.stopped();
    b.card.connectedCallback(); await b.last().reply(status());
    const before = b.text();
    if (late) await late.reply(status('download', 'running'));
    b.stopped(); assert.equal(b.text(), before);
  });
}

for (const [op, button, prior] of [['normalize', 'renormalize', ready], ['tokenize', 'tokenize', normalized]]) {
  test(`${op} keeps polling after old readiness and stops on failure`, async () => {
    const b = browser();
    await b.last().reply(status(null, 'idle', prior)); b.click(button);
    await b.last().reply(started(op));
    await (await b.poll()).reply(status(op, 'running', ready));
    assert.equal(b.calls.length, 3, 'prior readiness must not trigger a terminal refresh');
    await (await b.poll()).reply(status(op, 'failed', prior));
    b.stopped(); assert.match(b.text(), /Check disk space/);
  });
  test(`${op} failure without ready output stops immediately`, async () => {
    const b = browser();
    await b.last().reply(status(null, 'idle', prior)); b.click(button);
    await b.last().reply(started(op));
    await (await b.poll()).reply(status(op, 'failed', raw));
    b.stopped(); assert.match(b.text(), /Check disk space/);
  });
}

test('DELETE stays synchronous, locks controls and refreshes idle status', async () => {
  const b = browser();
  await b.last().reply(status('normalize', 'complete', normalized));
  b.click('delete'); b.locked();
  assert.equal(b.last().method, 'DELETE');
  assert.equal(b.last().url, '/api/datasets/demo');
  await b.last().reply({ status: 'ok' });
  assert.equal(b.last().method, 'GET');
  await b.last().reply(status()); b.stopped();
  assert.equal(b.el('delete').disabled, true);
  assert.equal(b.el('download').disabled, false);
  assert.equal(b.writes(), 1);
});

test('superseded initial response cannot override a newer active job', async () => {
  const b = browser();
  const late = b.last();
  b.card.refreshStatus();
  await b.last().reply(status('normalize', 'running', ready));
  await late.reply({ ...complete, job_id: 'old' });
  b.locked();
  await (await b.poll()).reply(complete); b.stopped();
  assert.equal(b.writes(), 0);
});

test('POST network loss never repeats the write; refresh finds the admitted job', async () => {
  const b = browser();
  await b.last().reply(status(null, 'idle', normalized)); b.click('tokenize');
  b.last().done = true; b.last().reject(new Error()); await flush();
  b.stopped(); b.locked();
  b.click('refresh'); await b.last().reply(status('tokenize', 'running', normalized));
  await (await b.poll()).reply(status('tokenize', 'complete', ready)); b.stopped();
  assert.equal(b.writes(), 1);
});

for (const outcome of ['complete', 'failed', 'replaced']) {
  test(`reload tracks external append: ${outcome} without web mutation`, async () => {
    const b = browser();
    assert.equal(b.el('append'), undefined);
    await b.last().reply(status('append', 'starting', ready));
    b.locked();
    assert.equal(b.text(), 'append: starting');
    await (await b.poll()).reply(status('append', 'running', ready));
    b.locked();
    assert.equal(b.text(), 'append: running');
    assert.equal(b.card.progressEl.value, 0);

    const terminal = outcome === 'failed' ? status('append', 'failed', ready)
      : status('append', 'complete', raw);
    if (outcome === 'replaced') terminal.job_id = 'B';
    await (await b.poll()).reply(terminal);
    b.stopped();
    assert.equal(b.writes(), 0);
    if (outcome === 'replaced') {
      b.locked();
      assert.match(b.text(), /Job changed.*Refresh status/);
      assert.equal(b.el('refresh').hidden, false);
      return;
    }
    assert.equal(b.el('preview').disabled, false);
    assert.equal(b.el('delete').disabled, false);
    assert.equal(b.el('tokenize').style.display, 'none');
    if (outcome === 'failed') {
      assert.equal(b.text(), 'append failed: Check disk space');
      assert.match(b.el('pipeline-status').textContent, /raw ✓.*normalized ✓.*tokenized ✓/);
      assert.equal(b.el('renormalize').disabled, false);
      assert.notEqual(b.el('renormalize').style.display, 'none');
      assert.equal(b.card.progressEl.value, 0);
    } else {
      assert.match(b.text(), /append complete.*needs normalization/);
      assert.match(b.el('pipeline-status').textContent, /raw ✓.*normalized ✗.*tokenized ✗/);
      assert.equal(b.el('normalize').disabled, false);
      assert.notEqual(b.el('normalize').style.display, 'none');
      assert.equal(b.el('renormalize').style.display, 'none');
      assert.equal(b.card.progressEl.value, 100);
    }
  });
}
