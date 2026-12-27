# Ollama client lifecycle and portability

[Maintenance #38](https://github.com/treytomes/scout-llm/issues/38) · REV-028 · 2026-12-27 · base `823cb3af` · Linux 6.8 x86-64, CPython 3.12.16

**Keep the five CLI workflows serialized.** The observed fork warnings are real;
the offline runs below did not demonstrate a deadlock. They do not establish
that forking from a multithreaded service is safe. No live model, server, socket,
production lock or checkpoint was used in this investigation.

## Who participates

The two generators (`scripts/generate_scout_dialogue.py` and
`scripts/generate_friction_dialogue.py`), `src/generate_tinystories_dialogue.py`,
`scripts/voice_calibration_train.py` and `src/conversation/claude_speaker.py`
construct `OllamaClient`. Calibration permits one worker. The conversation
orchestrator imports a timeout validator; it is not another transport.
`src/server/corpus/normalizers/speaker_rewriter.py` posts independently via
Requests and is **not** covered. Neither are other Ollama users. Do not infer
server-wide mutual exclusion.

## Boundaries for a future adapter (#15)

- `src/server/ai_clients/ollama_client.py` uses a fixed absolute lock
  `/home/trey/.cache/scout-llm/ollama.lock`, not the working directory, checkout,
  current `$HOME` or endpoint. Cooperating processes need a shared filesystem
  view of the same inode and permission to create/open it as the intended local
  account. Do not unlink or rotate it. Separate mounts, hosts or replacement
  files may not coordinate; a different account may get a permission error.
- `chat` starts a monotonic budget before polling nonblocking exclusive `flock`.
  Lock wait reduces transport time. `_request` forks while holding the open
  description. The child sets Linux `PR_SET_PDEATHSIG` to SIGKILL and checks the
  parent PID to cover early death. The signal is tied to the creating thread;
  parent PID checks alone are not thread supervision. Both processes must close
  the inherited description before the kernel releases this lock.
- The helper calls Requests with remaining time and writes a result to a private
  temporary file. The owner waits for exit and checks the deadline before and
  after reading. On timeout it kills a live helper, joins and closes it before
  leaving the lock. Normal owner cleanup and abrupt parent death are different:
  a dead owner cannot reap a child; an orphan may be a zombie pending collection.
- Killing the helper ends its local transport; **it is not an Ollama cancellation
  acknowledgement**. Server generation might continue. Mock results below measure
  transport entry/exit, not network shutdown latency, GPU work or server overlap.
- Explicit `fork`, Unix `fcntl`, Linux `prctl`, temporary-file access and the
  test suite’s `/proc` observations are portability constraints. A changed Python
  default start method does not override explicit `fork`. `spawn` is not a drop-in
  replacement: inherited lock lifetime, result transfer and parent-death behavior
  would all need proof. Keep #4 R-1/R-2, including deadline, errors, no late result,
  and lock identity. Review changes to those guarantees separately before coding.

## Offline observations and reproduction

From the checkout root with the test environment active, run the following once
per mode. The watchdog is outside the process under study. The pytest fixture
substitutes a temporary lock and intercepts HTTP. Warning counts include forks
from the test harness itself, not just transport helpers.

```sh
for mode in single thread; do
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 timeout -k 3s 25s python - "$mode" <<'PY'
import pytest, sys, threading, time
results = []
def run():
    results.append(pytest.main(['-v', '--tb=short', '-W', 'always::DeprecationWarning',
        '--durations=0', 'tests/test_ollama_client.py', '-k',
        'payload or lock_budget or shared_deadline or different_working or abrupt_owner']))
start = time.monotonic()
if sys.argv[1] == 'thread':
    t = threading.Thread(target=run)
    t.start()
    t.join()
else:
    run()
print('elapsed', time.monotonic() - start)
sys.exit(results[0] if results else 2)
PY
  echo "$mode exit=$?"
done
```

- Main thread: 5 passed, no warnings, 1.23 s elapsed. Worker thread with main
  waiting: 5 passed, 7 `fork()` deprecation warnings, 1.27 s elapsed. Neither
  watchdog expired. These are single observations, not performance estimates.
- Different-directory contention: 0.34 / 0.35 s test durations, two non-overlapping
  enter/leave pairs (peak one). Lock-only timeout: 0.08 s each. Trickling mock:
  0.61 s each including setup, against a 0.6 s client deadline with 0.25 s upper
  tolerance. The test checks reduced remaining budget, no late marker, no `/proc`
  entry and no waitable child. Abrupt owner exit: 0.02 s each; next request saw
  the prior helper absent or dead, not proof of orphan reaping by that owner.
- Additional one-off contention check: two callers synchronized by a barrier in
  one process, 2 s client budget, temporary lock, `_post` replaced by a 100 ms
  sleep bracketed by flushed PID markers, 12 s external watchdog. Plain threads:
  0.106 / 0.232 s; two-worker thread pool: 0.106 / 0.231 s. Both runs returned
  two successes, two fork warnings each, peak one operation, no active children
  and `waitpid(..., WNOHANG)` raised `ChildProcessError` for both helper PIDs.

## Test gaps (#14)

The permanent tests cover contention across processes, timeout cleanup and abrupt
owner exit. Running pytest in a worker does **not** make every child process
multithreaded. The same-process simultaneous thread cases above are diagnostic,
not permanent suite coverage. Before embedding the CLI client in a threaded
service, add bounded repeated contention and thread-exit cases, including a
thread that holds library state at fork. Keep a process-level watchdog outside
the client and check both helper death and lock reacquisition. No portability,
server cancellation or live inference result is claimed by line coverage.
