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
| `operon envs --try <name>` | Smoke test: starts it, takes one screenshot through it (saved under `.var/env-try/`), closes it. No model calls. Free for a sandbox or container. A billed environment (`azure-vm`, and `windows365` with `OPERON_W365_POWER=true`) starts a machine that costs money: it prints the cost and refuses unless you add `--yes` |

If a started guest machine stops answering (or the Azure ssh tunnel has closed), the next new desktop task
stops it and starts another; a stop or a resume never does.

An unknown name is refused at startup, and a provider whose `check()` fails stops the
desktop loop from being built, with the missing pieces in the error.

## Your open windows (KAN-205)

A desktop run on your own PC (`live`) leaves your open windows alone. A run hides every window
first (Win+D on Windows, ctrl+alt+d on the Linux desktop) only when it runs on a throwaway machine
(a provider with `throwaway = True`: `windows-sandbox`, `linux-container`, `dockur-windows`, `osworld`, `waa`), or when its request sets a `benchmark` name or `"clear_desktop": true`.
`azure-vm` and `windows365` are lasting machines, not throwaway ones, so like `live` they leave the windows
alone unless the request asks. The live desktop and hybrid benchmarks send `"clear_desktop": true`. A request with
`"clear_desktop": false` never hides them.

## Environments

| Name | Status | What it is |
|---|---|---|
| `live` | built | This machine's own screen, mouse and keyboard (today's behavior and the default). `OPERON_DESKTOP_PLATFORM=linux` still switches it to an X11 Linux desktop, as in the Linux container. |
| `windows-sandbox` | built, being tried on a real PC | A clean, throwaway Windows on a Windows 10/11 Pro PC, wiped on close (below) |
| `linux-container` | built, being tried on a real PC | A Linux (XFCE) desktop in a Docker container on this machine (below) |
| `osworld` | built (KAN-169) | An OSWorld task VM reached at `OPERON_OSWORLD_URL`; used by `python -m evals.osworld` and the "Run OSWorld test tasks (own VM)" workflow, and by `python -m evals.osworld_full` and the "Run OSWorld full list, one part (own VM)" workflow (OSWorld 2.0 has its own, `osworld-v2-bench.yml`), see `docs/osworld-runner.md` (25 fixed OSWorld-Verified tasks, scored by OSWorld). The sanity test (`sanity.yml`; 15 tasks of our own, started by hand after Vickey's OK), the one exception to public benchmarks only, also uses it, on OSWorld's docker desktop on the same Google Cloud VM. Vision-only: screenshots in, pyautogui input out |
| `waa` | built (KAN-184), not yet run against a real WAA VM | A Windows Agent Arena task VM (Windows 11) reached at `OPERON_WAA_URL`; the OSWorld executor with a Windows guest (below); benchmark runs are started with `waa-bench.yml`. Vision-only: screenshots in, pyautogui input out |
| `dockur-windows` | built (KAN-80 part 1), not yet tried on a real KVM host | Windows inside Docker on a Linux host with KVM (below) |
| `azure-vm` | built (KAN-80), not tried on a real VM | An existing Windows VM in Azure, started on demand and deallocated after. **Starting it starts a billed VM** (below) |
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
holds only a one-time token. It has no stored secrets to mask with, so it cuts no long tool or control text itself:
it returns the longer text and its true length, and the host masks, then cuts (`guest_cuts.py`). The live view and takeover go through the guest too, and so does the extra screenshot of the fresh look (`OPERON_FRESH_LOOK`); OSWorld takes it from the VM.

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

With `OPERON_W365_POWER=true` Operon powers the Cloud PC on, which can bill: the API then starts it on the first desktop run, not at
boot, and `operon envs --try windows365` needs `--yes`. With power off it never starts or stops anything billed. A Cloud PC that Graph
already reports as running is left on at stop (Operon powers off only what it powered on). Under `operon serve` (or `operon app`, where closing the window stops the machine; let it finish) a powered Cloud PC stays on
until the API shuts down; there is no idle stop.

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

## Windows Agent Arena (`waa`, KAN-184)

Windows Agent Arena (WAA, Microsoft) is a public benchmark of Windows 11 tasks. Each task VM runs the same small Flask
server OSWorld's does (`GET /screenshot`, `POST /execute`, port 5000), so `waa` reuses `OSWorldExecutor`
(`src/operon/environments/osworld.py`) with its Windows guest (`WINDOWS_GUEST`); the provider is `environments/waa.py`.
Nothing changes unless `OPERON_ENVIRONMENT=waa`. It has not yet run against a real WAA VM.

- `OPERON_WAA_URL` is the VM's server, for example `http://20.20.20.21:5000`; `OPERON_WAA_POST_ACTION_WAIT_S` is the same
  settle wait as OSWorld's. A run here counts as a benchmark run (like `osworld`), and the Windows app catalog is used
  whatever the host runs on.
- Vision-only. The OSWorld tool runner and structure backend are Linux-only, so `check()` refuses to start (and
  `operon envs` shows it not ready) while `OPERON_TOOLS` is on (it is on by default: set `OPERON_TOOLS=off`) or
  `OPERON_STRUCTURE` or `OPERON_STRUCTURE_READ` is on.
- Input scripts run with `python -c` (WAA's interpreter), not `python3`. Text pyautogui cannot type (non-ASCII, and `<`)
  is typed with `SendInput` Unicode key events, one UTF-16 unit at a time; no clipboard, and an error fails the step.
- `launch_app` runs `cmd /c start "" <app>` for an app in the Windows catalog.
- A typed secret may only go to a loopback VM, as on OSWorld.
- Scoring is WAA's own evaluator, run by `python -m evals.waa`; Operon's done-check is never the score.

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
`OPERON_SANDBOX_MEMORY_MB` (unset: 2048 on a PC with under 12 GB, else 4096; set a number to override), `OPERON_SANDBOX_START_TIMEOUT` (240 seconds). Once the sandbox has run its logon command the guest gets at least 150 more seconds to report ready, even if the budget is used up. If the sandbox closes before the guest is up (a busy or low-memory PC), the start is retried once, so the worst case is about two budgets plus up to 90 s waiting for the closing sandbox between them, and up to 90 s waiting for any earlier sandbox before the first try.

The sandbox has no Notepad or other Store apps, and no sign-ins. To try it for free on your PC,
run `operon envs --try windows-sandbox`: it starts the sandbox, takes one screenshot and closes
it, with no model calls.

## Linux desktop container (`linux-container`)

Needs Docker Desktop (or any Docker engine) running. `operon envs` shows `linux-container  ready`
once Docker answers.

The first start builds the image from `docker/linux-desktop/Dockerfile` (Debian trixie with
Python 3.14, Xvfb, XFCE, Mousepad, Galculator, Thunar, Ristretto, LibreOffice Calc, Chromium, Firefox ESR, and
Operon's dependencies), which takes a few minutes. Later starts take seconds. The image tag
is a hash of the Dockerfile, the entrypoint and `pyproject.toml`, so a dependency change
builds a new image by itself. Each start runs one fresh container (`docker run --rm`):

- the guest port is published on `127.0.0.1` only, at a port Docker picks;
- the guest token goes in through the `docker` client's environment, not its command line;
- the host's `src` folder is mounted read-only over the image's copy, so code changes need no rebuild;
- not `.env`, not `~/.operon`: the Gemini key stays on the host.

`stop()` removes the container, so every run starts from a clean desktop. The screen is
1280x800. Of LibreOffice only Calc is in the image, so `spreadsheet` can be launched there
but `document` (Writer) cannot.

Settings: `OPERON_CONTAINER_IMAGE` (use a prebuilt image), `OPERON_CONTAINER_START_TIMEOUT`
(120 seconds), `OPERON_CONTAINER_CA_BUNDLE` (a CA bundle for pip during the build, behind a
TLS-inspecting proxy).

**`DOCKER_HOST` is not passed on** (to `linux-container`, `dockur-windows`, or any process Operon starts through `launch_env()`, which
`windows-sandbox` also uses). If Docker is reached only through `DOCKER_HOST` (rootless Docker, colima, a remote engine), `operon envs`
says "Docker is not running" although it is. Fix it without the variable: make that engine the Docker client's default with
`docker context create <name> --docker host=<the DOCKER_HOST value>` then `docker context use <name>` (the context is stored in your
Docker config, which Operon's `docker` calls still read through `HOME`), or expose the engine at the default socket. Operon's docker
calls also drop `DOCKER_CONFIG`, so a context stored outside the default config folder under `HOME` (or `USERPROFILE` on Windows) is not seen.

`/health` (no key needed) now carries `start_budget_s`, a plain number of seconds (0 for the live desktop) that tells a remote
client how long to wait for a start. The API binds to loopback, and the number only hints at which environment runs.

## Windows in a container (`dockur-windows`)

Needs a Linux host with `/dev/kvm` and Docker. `operon envs` shows `dockur-windows  ready` once
KVM, Docker, the pinned image and a source checkout are all present; `check()` changes nothing.
By default Operon never downloads the image: run `docker pull dockurr/windows:5.14` (or the tag in
`OPERON_DOCKUR_IMAGE`) yourself, or set `OPERON_DOCKUR_PULL=on`.

How it starts (assumptions, not yet run against a real KVM host: verify them against the README of
the image tag you pin): `start()` runs one `docker run` with `--device /dev/kvm`, `/dev/net/tun`,
`NET_ADMIN`, dockur's `VERSION`, `RAM_SIZE`, `CPU_CORES` and `DISK_SIZE` variables, the Windows disk
folder at `/storage` and an OEM folder at `/oem`. dockur copies `/oem` to `C:\OEM` and runs its
`install.bat` once, after it installs Windows; ours downloads Python from `OPERON_DOCKUR_PYTHON_URL`,
runs `pip install` on the copy of this checkout's `src` and `pyproject.toml` that sits in the OEM
folder, opens the guest port in the Windows firewall, and registers a logon task that runs
`operon guest`. dockur's NAT forwards the published port to the Windows VM. The guest port is
published on `127.0.0.1` only, so the host reaches it at a loopback address (secrets may be sent to
it) and no other machine can.

The first start installs Windows and takes a long time (`OPERON_DOCKUR_BOOT_TIMEOUT`, 1800 seconds by
default); later starts boot the saved disk. Because the install hook runs once per disk, the guest
token is created with the disk and kept in the storage folder (owner-only), never on a command line or in the
container's environment, and the `OPERON_TOOLS` setting is baked in at install time (delete the storage
folder to reinstall). The Gemini key, `.env` and `~/.operon` never go in. `stop()` removes the container
and keeps the disk. The `docker` client runs with the restricted `launch_env()` environment, so a
`DOCKER_HOST` or proxy variable is not passed on.

Settings: `OPERON_DOCKUR_IMAGE`, `_PULL`, `_PORT`, `_RAM`, `_CPUS`, `_DISK`, `_VERSION`, `_STORAGE`,
`_PYTHON_URL`, `_BOOT_TIMEOUT` (see [configuration.md](configuration.md)).
## Azure VM (`azure-vm`)

**Cost warning: starting this provider starts a billed VM.** `start()` runs `az vm start`; the VM bills
(compute) until `stop()` runs `az vm deallocate` (deallocate, not just a shutdown inside Windows, which
keeps billing). A failed start deallocates too. If the deallocate fails, `stop()` raises an error that says
the VM may still be billing and gives the exact `az vm deallocate` command; do not ignore it. Disk and IP
cost a few dollars a month even when deallocated. `operon envs` and `check()` never start anything.

A VM that was **already running** when Operon starts is left running: Operon deallocates only a VM it started itself (it reads the
power state first), so your own RDP session or the bench runner is not cut off. If the power state cannot be read, Operon
refuses to start and touches nothing (it cannot tell whether the VM is someone else's). The API does not start this provider at boot (`operon serve`): it starts on the
first desktop run, and `operon envs --try azure-vm` needs `--yes`.

A VM in a **transitional state** (`VM starting`, `VM stopping`, `VM deallocating`) is not Operon's to take over: start refuses with a
message and touches nothing, so it never deallocates a machine another session is bringing up or down. Try again once it is running or
deallocated. After a **crash** of Operon itself, the VM it started is still running, so the next start sees it as already running and
adopts it as somebody else's: it is not deallocated by Operon. Only the `az vm auto-shutdown` backstop below stops it then.

**A billed machine stays on until the API shuts down.** Under `operon serve` the VM (or powered Cloud PC) starts on the first desktop run
and Operon stops it only when the API shuts down cleanly. There is no idle stop: a server left running keeps the machine, and its bill,
running. Stop the API when you are done. With `operon app`, closing the window stops the API and then the machine, which can take a few minutes: let it finish.

As a backstop in case `stop()` never runs (a killed process, a lost PC), set `az vm auto-shutdown` on the VM (see
`docs/azure-desktop-runner.md`), for example `az vm auto-shutdown -g <group> -n <vm> --time 0200`: a forgotten VM then stops billing
by itself at that hour.

Needs the Azure CLI (`az login` done) and an OpenSSH client on this PC. Settings (see `docs/configuration.md`):
`OPERON_AZURE_VM_NAME`, `OPERON_AZURE_RESOURCE_GROUP`, `OPERON_AZURE_SSH_USER`, `OPERON_AZURE_SSH_KNOWN_HOSTS`
(required), `OPERON_AZURE_SSH_KEY` (optional), ports and timeouts. No setting holds a secret.

How it runs: `az vm start --no-wait`, then poll `az vm show -d` until the VM is running with a public IP
(`OPERON_AZURE_START_TIMEOUT`). Then ssh writes the one-time guest token on the VM and runs its
`OperonGuest` scheduled task, and `ssh -N -L 127.0.0.1:<local>:127.0.0.1:<guest port>` opens a tunnel. The guest
listens on the VM's own loopback only, and Operon talks to `http://127.0.0.1:<local>`, so nothing crosses the
network in plain HTTP and a typed secret (loopback rule in `core/vault.py`) is allowed to go to it without loosening
that rule. Host keys are always checked (`StrictHostKeyChecking=yes`, your known_hosts file, entry named after the VM).
Every process is started with an argument list (no shell) and the scrubbed `launch_env()`: that drops `SSH_AUTH_SOCK`, so
ssh uses key files (`OPERON_AZURE_SSH_KEY` or your default keys), not an agent. The known_hosts path is passed in
double quotes (OpenSSH splits an `-o` value on spaces), so a Windows profile name with a space works.

Every start gives the guest a new token, and the guest reads its token only when it starts. So the ssh command ends
the `OperonGuest` task (`schtasks /end`, harmless when it is not running) before it runs it again. Without that, a VM
that was already running would keep its old guest, which Task Scheduler does not start twice, and Operon's new token
would be refused. A VM Operon did not start is still left running when the run ends; only its guest restarts.

Why ssh to start the guest and not `az vm run-command invoke`: run-command takes the script as an argument (the token
would be in this PC's process list and in the script Azure stores on the VM and the output it keeps) and runs outside
the signed-in desktop session, where there is no screen to capture. ssh carries the token on stdin only.

One-time VM setup (on the VM, as an admin; the existing `operon-desktop` VM in `docs/azure-desktop-runner.md` is a base):

1. Install the OpenSSH Server feature and put your public key in `administrators_authorized_keys` (or the user's
   `authorized_keys`); allow port 22 from your IP only in the network security group.
2. Install Operon on the VM and set the desktop user to sign in automatically (the guest needs a signed-in desktop).
3. Create a scheduled task named `OperonGuest`, run as that signed-in user, "run only when user is logged on",
   not started automatically, with the action `python -m operon.cli guest --host 127.0.0.1 --port 8765 --token-file C:\operon-guest\token.txt --log-file C:\operon-guest\guest.log`
   (set `OPERON_TOOLS` and `OPERON_DPI_AWARE` in the task's environment if you want them: the host does not pass them on this provider).
4. On this PC, put the VM's host key in a known_hosts file under the VM's name, for example the line `operon-desktop ssh-ed25519 AAAA...`,
   and check its fingerprint against the one the VM shows (`ssh-keygen -lf` on the VM's host key file) before you trust it.

Limits: one run at a time (one tunnel, one VM); if the ssh tunnel dies mid-run the run's next call fails and the
run ends (the run's shutdown still deallocates). Tested offline only (fake `az` and `ssh`); no real VM has been started.

## Tools inside a guest machine

The model's tools (`OPERON_TOOLS`: files, web) run where the desktop is. For `windows-sandbox`,
`linux-container` and `dockur-windows`, the host does not wrap the executor with its own tools. It passes its
tool setting to the guest instead, and the guest runs the tools inside the machine, so a
file a task writes lands in the sandbox or container, never on the host. A batch of actions
is split on the host, so a stop or a trust-gate block between two actions still holds.

`azure-vm` and `windows365` are guest machines too, but the host does not pass `OPERON_TOOLS` to them: the
guest there is started by the VM's `OperonGuest` scheduled task (`azure-vm`) or by you on the Cloud PC
(`windows365`), so set `OPERON_TOOLS` (and `OPERON_DPI_AWARE`) in that task's or that shell's own environment. The tools run only inside
the guest, never on the host, and only if the guest's own environment turns them on; keep it the same as the host's setting.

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
`OPERON_STRUCTURE_READ=on` gives `read_controls` alone.

## Writing a provider

Subclass `EnvironmentProvider`, set `name` and `summary` (and `runs_on_host = False` for a machine reached through the guest agent;
`experimental = True` for a provider on a preview or unverified service, which `operon envs` says; `billed = True`, or a `billed` property
when a setting decides, for a machine that bills while it runs: it is then not started at API boot but on the first desktop run, and
`operon envs --try` needs `--yes`; `throwaway = True` for a machine made for the run and wiped after, so a run there hides open windows), implement `platform()`
(`windows` or `linux`) and `build_executor()`, and override `check()`, `start()` and
`stop()` when the machine needs them (`start` and `stop` must be safe to call twice).
Register it in `registry._PROVIDERS` with a factory that imports lazily, so an unused
provider's dependencies are never loaded. For a machine reached through the guest agent, subclass `GuestProvider`
instead: it owns the token, the wait for the guest and `build_executor()`. Override `start_budget_s` (the longest
`start()` may take) when the machine has to boot. Add offline tests under `tests/environments/`.

## Checkpoints and resume

Run state is saved to `state.json` as a run goes. With `OPERON_CHECKPOINTS` on (the default), starting the API
marks runs the last process left in flight as interrupted instead of stranding them, and
`operon runs --interrupted` and the Run room's home page list them. `operon resume <run_id>` (or
`POST /run/{id}/resume-interrupted`) continues one from the current screen. A restart cannot
bring back the browser page, a sandbox's open apps or the model's conversation, so the model gets
the task, the saved actions and a fresh screenshot. For a sandbox or container environment,
resume starts a fresh machine, so a task that needs the old one's state should be started again.
Nothing resumes automatically: a desktop run would take the mouse.

## Linux accessibility backend (KAN-272)

With `OPERON_STRUCTURE=on` or `OPERON_STRUCTURE_READ=on`, `LinuxDesktopExecutor` exposes a structure backend
(`LinuxAtspiBackend`, `src/operon/executor/atspi_backend.py`) that reads and acts on the Linux
accessibility tree (AT-SPI). It runs `atspi_helper.py` with the system `/usr/bin/python3`
(python3-gi and gir1.2-atspi-2.0; the project venv cannot import `gi`), with a 10 s limit per call.
`read` lists the visible, labelled controls of the active window (at most 150, `truncated` when more);
a password field never reports its text. A handle is the control's own object id plus role and name (never its
place in the tree, so a list that shifts cannot point it at a look-alike), and `act` refuses when that
object is gone or changed. When there is no helper, no tree or a crash, `read` returns an empty
`no-accessibility-tree` snapshot and `act` a failed result; an `act` that times out raises a timeout, so the
structure runner tells the model the outcome is uncertain and to check the screen. The Linux desktop
container installs the packages and starts one session bus shared with the guest agent. In the container only
reading works: `act_on_controls` is refused there (see `docs/structure-tools.md`). Off by default.
