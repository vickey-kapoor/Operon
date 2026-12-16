# Run environments (KAN-80)

A desktop run happens on one machine. An **environment provider** owns that machine:
it checks that the machine can be used, gets it ready, builds the desktop executor
that drives it, and cleans it up at shutdown. The control loop only sees the executor,
so adding a new place to run is a new provider, not a change to the loop.

```
OPERON_ENVIRONMENT=<name>  ->  get_provider()  ->  check() -> start() -> build_executor()
                                                        ... runs ...
                         API / `operon run` shutdown  ->  executor.aclose() -> stop()
```

Code: `src/operon/environments/` (`base.py` is the interface, `registry.py` the names).

## Choosing one

| How | Effect |
|---|---|
| `OPERON_ENVIRONMENT=<name>` in `.env` | Every desktop run on this API uses it |
| `operon run --desktop --env <name> "task"` | One local run uses it (not with `--request`: the API you send to uses its own setting) |
| `operon envs` | Lists every environment, whether it is ready here, and which one is selected |
| `operon envs --try <name>` | Free smoke test: starts it, takes one screenshot through it (saved under `.var/env-try/`), closes it. No model calls |

An unknown name is refused at startup, and a provider whose `check()` fails stops the
desktop loop from being built, with the missing pieces in the error.

## Your open windows (KAN-205)

A desktop run on your own PC (`live`) leaves your open windows alone. A run hides every window
first (Win+D on Windows, ctrl+alt+d on the Linux desktop) only when it runs on a throwaway machine
(any environment but `live`), or when its request sets a `benchmark` name or `"clear_desktop": true`.
The live desktop and hybrid benchmarks send `"clear_desktop": true`. A request with
`"clear_desktop": false` never hides them.

## Environments

| Name | Status | What it is |
|---|---|---|
| `live` | built | This machine's own screen, mouse and keyboard (today's behavior and the default). `OPERON_DESKTOP_PLATFORM=linux` still switches it to an X11 Linux desktop, as in the Linux container. |
| `windows-sandbox` | built, being tried on a real PC | A clean, throwaway Windows on a Windows 10/11 Pro PC, wiped on close (below) |
| `linux-container` | built, being tried on a real PC | A Linux (XFCE) desktop in a Docker container on this machine (below) |
| `osworld` | built (KAN-169) | An OSWorld task VM reached at `OPERON_OSWORLD_URL`; used by `python -m evals.osworld` and the "Run OSWorld test tasks (own VM)" workflow, see `docs/osworld-runner.md` (25 fixed OSWorld-Verified tasks, scored by OSWorld). Vision-only: screenshots in, pyautogui input out |
| Azure VM | planned | The Azure VMs Operon already uses (the Desktop bench runner) |
| dockur/windows | planned | Windows inside Docker on a Linux host with KVM |
| `windows365` | built, EXPERIMENTAL (KAN-80 part 3) | A Windows 365 Cloud PC, reached through a loopback forward to its guest agent (below). Microsoft's agent-oriented Cloud PC APIs are in preview, so the Graph calls are unverified |

They are built one at a time, each tested before the next starts.

## Machines Operon does not run on: the guest agent

The live desktop is driven in-process. Every other environment runs a small **guest
agent** on its machine (`operon guest`, `src/operon/environments/guest.py`) and the host
drives it with `RemoteDesktopExecutor` (`remote.py`):

```
host: API, loop, Gemini calls, run files          machine: operon guest (token-guarded HTTP)
  RemoteDesktopExecutor  -- capture / execute -->   the machine's DesktopExecutor
                         <-- PNG bytes, results --  (visual servo, app catalog as usual)
```

The Gemini key, the model calls and the run artifacts stay on the host; screenshots and
traces travel back as bytes and are written under the host's artifact folder. The guest
holds only a one-time token. The live view and takeover go through the guest too, and so does the extra screenshot of the fresh look (`OPERON_FRESH_LOOK`); OSWorld takes it from the VM.

## Windows 365 Cloud PC (`windows365`, experimental)

`operon envs` lists it as experimental. Nothing here has run against a real tenant.

A Cloud PC has no inbound port, and Operon never opens the guest agent on a public address (a secret typed
into the machine is only ever sent to loopback; that rule is not loosened). So **you** bring the guest to this
machine's loopback, for example an outbound `ssh -R` from the Cloud PC to a host you control and an `ssh -L` from
this machine to that host. Operon does not start or manage the tunnel. It only accepts
`OPERON_W365_GUEST_URL=http://127.0.0.1:<port>` (also `localhost` or `[::1]`, with a port, nothing else) and fails
closed on anything else, in `operon envs` and at start.

Setup:

1. On the Cloud PC run `operon guest` with a token you chose (`OPERON_GUEST_TOKEN`), and set up the tunnel.
2. Store both tokens in the OS credential store, never in a plain setting or a file:
   `operon keys set W365_GRAPH_TOKEN` (a Microsoft Graph token that may read, and with `OPERON_W365_POWER`, power the Cloud PC)
   and `operon keys set W365_GUEST_TOKEN` (the guest token from step 1). Both are masked in `settings.json` and never logged.
3. Set `OPERON_ENVIRONMENT=windows365`, `OPERON_W365_CLOUD_PC_ID`, `OPERON_W365_GUEST_URL`. Check with `operon envs`,
   then `operon envs --try windows365` (one screenshot, no model call).

`start()` reads the Cloud PC from Graph (proves the id and the token), powers it on only when `OPERON_W365_POWER=true`,
then waits at most `OPERON_W365_START_TIMEOUT` seconds (default 300) for the guest's `/health`. `stop()` powers it off
only if Operon powered it on, once; a failed power-off is printed and logged loudly (the PC may keep billing) and raised.
Graph calls use httpx with `trust_env=False`, no redirects, 20 s timeouts, and the token only in the `Authorization` header.

What was NOT verified, and must be checked before a real run:

- The Graph paths are assumed: `GET /beta/deviceManagement/virtualEndpoint/cloudPCs/{id}`, and
  `POST .../{id}/powerOn` and `.../{id}/powerOff`. The first is a documented Cloud PC read; `powerOn` and `powerOff`
  are believed to exist only for some Cloud PC types (frontline or shared) in the beta endpoint. If your Cloud PC
  does not support them, leave `OPERON_W365_POWER=false` and power it yourself. They live as constants in
  `src/operon/environments/windows365.py`.
- Which Graph permission or token type the calls need, and how long such a token lives (a short-lived token needs
  re-storing with `operon keys set`; there is no refresh).
- That the guest agent runs on a Cloud PC's session desktop (it needs a logged-in interactive session), and how a
  Cloud PC's lock screen or idle disconnect affects screenshots.
- Microsoft's agent-oriented Windows 365 APIs (preview) may replace this transport; the provider only needs
  `GraphCloudPc` swapped.

## Windows Sandbox (`windows-sandbox`)

One-time setup on the PC (admin PowerShell, then restart):

```powershell
Enable-WindowsOptionalFeature -Online -FeatureName Containers-DisposableClientVM -All
```

Then `operon envs` shows `windows-sandbox  ready`. Run with
`operon run --desktop --env windows-sandbox "task"`, or set `OPERON_ENVIRONMENT=windows-sandbox`
for the API (it opens the sandbox at startup and closes it at shutdown).

How it starts: the provider writes `~/.operon/windows-sandbox/operon.wsb` and opens it. The
sandbox maps, read-only and at the same paths, this PC's Python, Operon's virtualenv and
Operon's source folder, so nothing is installed inside. Its logon command (`exchange/start-guest.cmd`)
opens the guest's port in the sandbox firewall and starts `operon guest` with a windowless
Python; the guest writes its address to `exchange/ready.json` and logs to `exchange/guest.log`.

What is shared: those read-only folders and the writable `exchange` folder (token, logon
script, ready file, log). Not the repo root (so not `.env`) and not `~/.operon`. Clipboard,
printer, microphone and camera redirection are off. Everything inside is wiped on close.

Limits: one sandbox at a time (a Windows rule); the Microsoft Store Python cannot be shared,
so use Python from python.org; screen recordings stay inside the sandbox. Settings:
`OPERON_SANDBOX_MEMORY_MB` (4096), `OPERON_SANDBOX_START_TIMEOUT` (240 seconds). Once the sandbox has run its logon command the guest gets at least 150 more seconds to report ready, even if the budget is used up. If the sandbox closes before the guest is up (a busy or low-memory PC), the start is retried once, so the worst case is about two budgets plus up to 90 s waiting for the closing sandbox between them, and up to 90 s waiting for any earlier sandbox before the first try.

### End-to-end test (KAN-93)

`tests/desktop_e2e_windows/` runs the real agent loop against a real Windows desktop in the
sandbox with a scripted model, so it costs nothing. It opens one sandbox for the whole module
(about two minutes to boot), has Notepad save a file into the shared `exchange` folder and
grades from that file. It skips when Windows Sandbox is not ready, and is deselected by default:

```powershell
$env:GEMINI_API_KEY = "fake-test-key"; .venv\Scripts\python -m pytest tests/desktop_e2e_windows -m windows_sandbox -o addopts=""
```

Close any other Windows Sandbox first (only one can run at a time).

## Linux desktop container (`linux-container`)

Needs Docker Desktop (or any Docker engine) running. `operon envs` shows `linux-container  ready`
once Docker answers.

The first start builds the image from `docker/linux-desktop/Dockerfile` (Debian trixie with
Python 3.14, Xvfb, XFCE, Mousepad, Galculator, Thunar, Ristretto, Chromium, Firefox ESR, and
Operon's dependencies), which takes a few minutes. Later starts take seconds. The image tag
is a hash of the Dockerfile, the entrypoint and `pyproject.toml`, so a dependency change
builds a new image by itself. Each start runs one fresh container (`docker run --rm`):

- the guest port is published on `127.0.0.1` only, at a port Docker picks;
- the guest token goes in through the `docker` client's environment, not its command line;
- the host's `src` folder is mounted read-only over the image's copy, so code changes need no rebuild;
- not `.env`, not `~/.operon`: the Gemini key stays on the host.

`stop()` removes the container, so every run starts from a clean desktop. The screen is
1280x800. LibreOffice is not in the image (it would add about 600 MB), so the `spreadsheet`
and `document` apps cannot be launched there.

Settings: `OPERON_CONTAINER_IMAGE` (use a prebuilt image), `OPERON_CONTAINER_START_TIMEOUT`
(120 seconds), `OPERON_CONTAINER_CA_BUNDLE` (a CA bundle for pip during the build, behind a
TLS-inspecting proxy).

## Tools inside a guest machine

The model's tools (`OPERON_TOOLS`: files, web) run where the desktop is. For `windows-sandbox`
and `linux-container`, the host does not wrap the executor with its own tools. It passes its
tool setting to the guest instead, and the guest runs the tools inside the machine, so a
file a task writes lands in the sandbox or container, never on the host. A batch of actions
is split on the host, so a stop or a trust-gate block between two actions still holds.

For `osworld` the host wraps the executor itself, with a runner (`environments/osworld_tools.py`) that
runs `read_file`, `list_dir`, `write_file` and `run_shell` on the VM through its `/execute` endpoint
(a shell command is capped at 60 s there); `http_get` is fetched from the host with the same address guard.
The file guard still judges paths on the host's rules, so a relative path is checked against the host's home.
Because only the VM can see its own symlinks, the file tools on the VM refuse any path that goes through one (a
symlinked folder or file; for a write, the nearest folder that exists), so a link cannot lead out of
`OPERON_ALLOWED_FILE_ROOTS`. A large `write_file` is sent in chunks of about 36 KB to a temp file beside the target and
renamed into place when complete (Linux limits one command argument to about 128 KB).

With `OPERON_STRUCTURE=on` the same wrapper also gives the model `read_controls` and `act_on_controls` on the
VM (`environments/osworld_structure.py`, see `docs/structure-tools.md`), even when `OPERON_TOOLS` is off.

## Writing a provider

Subclass `EnvironmentProvider`, set `name` and `summary` (and `runs_on_host = False` for a machine reached through the guest agent), implement `platform()`
(`windows` or `linux`) and `build_executor()`, and override `check()`, `start()` and
`stop()` when the machine needs them (`start` and `stop` must be safe to call twice).
Register it in `registry._PROVIDERS` with a factory that imports lazily, so an unused
provider's dependencies are never loaded. Add offline tests under `tests/environments/`.

## Checkpoints and resume

Run state is saved to `state.json` as a run goes. With `OPERON_CHECKPOINTS=on`, starting the API
marks runs the last process left in flight as interrupted instead of stranding them, and
`operon runs --interrupted` lists them. `operon resume <run_id>` (or
`POST /run/{id}/resume-interrupted`) continues one from the current screen. A restart cannot
bring back the browser page, a sandbox's open apps or the model's conversation, so the model gets
the task, the saved actions and a fresh screenshot. For a sandbox or container environment,
resume starts a fresh machine, so a task that needs the old one's state should be started again.
Nothing resumes automatically: a desktop run would take the mouse.

## Linux accessibility backend (KAN-272)

With `OPERON_STRUCTURE=on`, `LinuxDesktopExecutor` exposes a structure backend
(`LinuxAtspiBackend`, `src/operon/executor/atspi_backend.py`) that reads and acts on the Linux
accessibility tree (AT-SPI). It runs `atspi_helper.py` with the system `/usr/bin/python3`
(python3-gi and gir1.2-atspi-2.0; the project venv cannot import `gi`), with a 10 s limit per call.
`read` lists the visible, labelled controls of the active window (at most 150, `truncated` when more);
a password field never reports its text. A handle is the control's own object id plus role and name (never its
place in the tree, so a list that shifts cannot point it at a look-alike), and `act` refuses when that
object is gone or changed. When there is no helper, no tree or a crash, `read` returns an empty
`no-accessibility-tree` snapshot and `act` a failed result; an `act` that times out raises a timeout, so the
structure runner tells the model the outcome is uncertain and to check the screen. The Linux desktop
container installs the packages and starts one session bus shared with the guest agent. Off by default.
