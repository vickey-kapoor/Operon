# Contributing to Operon

Thanks for taking a look. Operon is early — the architecture is still moving, so
open an issue before starting anything large.

## Setup

See [Quick Start](README.md#quick-start). Then confirm your environment is sane:

```bash
GEMINI_API_KEY=fake-test-key python -m pytest tests -q
ruff check src tests evals --select E,F,W,I --ignore E501
mypy
```

The offline suite (over 10,000 tests) should pass with no network access; some tests skip depending on your
system. Add `-n auto` to run it on all your CPU cores. If it doesn't pass, that's a bug in the setup instructions — please report it.

## Before you open a PR

- `ruff check src tests evals --select E,F,W,I --ignore E501` is clean
- `mypy` is clean (every module is checked; don't add an `ignore_errors` override)
- The offline suite passes
- New behaviour has a test that runs **without** a live server or a real screen.
  If you genuinely can't test it offline, mark it `@pytest.mark.live_server` and
  say so in the PR — but that code path won't be covered by CI, so keep it thin.

CI runs the offline suite on Python 3.14 on Linux (with a coverage report) and Windows, plus ruff and mypy. Two `live_server` files
(`tests/integration/test_e2e_quick_tasks.py`, `test_bug_fixes_verification.py`) run in the "Live server tests" job, which starts the API
itself. The scripted evals run on every PR too, and so do the browser, desktop and Run room end-to-end tests, except on a docs-only PR:
there the Windows, browser, desktop and Run room jobs skip their steps and pass. `tests/docs_only.sh` decides what counts as docs-only
(`README.md`, for example, does not). The Security workflow (secret, dependency, code and workflow scans) also runs on every PR; see [Automated checks](SECURITY.md#automated-checks).

## Reporting bugs

Agent failures are hard to debug from a description alone. Operon writes
everything needed to `.var/runs/<run_id>/` (`~/.operon/runs/<run_id>/` when installed with pip) — screenshots, model I/O, policy
decisions, execution traces. Please include:

- The instruction you gave and the environment (browser or desktop)
- The backend and model (`OPERON_BROWSER_BACKEND`, `OPERON_BROWSER_MODEL`, etc.)
- The run ID, and the relevant slice of the run artifacts

**Screenshots in run artifacts capture your whole screen.** Check them for
credentials, tokens, and personal information before attaching anything.

"The agent did the wrong thing" is a valid and useful bug report. So is "the
agent was correct but took 70 seconds" — perception latency is a known weak
point and data on where time goes is welcome.

## Things worth knowing

- **Pixels are the default and the fallback; structure is a tool the model chooses.** Operon is
  becoming hybrid (code, screen structure, pixels; RFC 0004). Reading the DOM or accessibility tree
  is welcome only as an off-by-default, model-called structure tool that passes the same safety gates
  as a click. Reaching for it inside perception or policy to make targeting easier still defeats the point;
  improving *perception* is the fix for bad pixel targeting.
- **One harness, no rules around the model.** The Full harness was removed (KAN-183). The thin
  harness never replaces, retries or resets the model's action: fix failures through what the
  model sees or the executor.
- **Experimental work goes behind an env flag, defaulting to off.** See the
  `OPERON_SETTLE_DETECT` and `OPERON_CHANGE_NOTE` flags for the
  pattern, and `docs/rfcs/` for the shape of a larger proposal.
- **`.env.example` is a contract.** Every variable in it must be read by code in
  `src/`. Don't document configuration that isn't wired up.

## Security

Don't file security issues publicly — see [SECURITY.md](SECURITY.md).

## Code of conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
