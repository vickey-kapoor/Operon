# Start tasks from your phone

Off by default. You start and follow browser tasks from your phone; your PC is never opened to the internet.
The design and its limits are in [RFC 0005](rfcs/0005-remote-tasks.md). Not yet tried from a real phone.

## Set up (Windows and phone)

1. Install [Tailscale](https://tailscale.com/download) on the PC and on the phone and sign in to the same
   account. Turn on two-step sign-in for that account. The Personal plan is $0 for non-commercial use.
2. In Operon's `.env`, set:

   ```
   OPERON_REMOTE=on
   OPERON_REMOTE_USER=you@example.com
   ```

   `OPERON_REMOTE_USER` is the login Tailscale shows for your account.
3. Start Operon (`operon serve`). It now also listens on `127.0.0.1:8081`, for the phone only. The log says
   why if it does not: an empty `OPERON_REMOTE_USER`, `OPERON_TRUST_GATE=off`, authentication off, no
   dollar limit (`OPERON_MAX_TASK_USD=0`, or a model Operon has no price for), or a busy port
   (`OPERON_REMOTE_PORT`).
4. In a PowerShell window on the PC:

   ```
   tailscale serve --bg 8081
   ```

   It prints your PC's `https://...ts.net` address. Forward port 8081 only, never the main port, and
   **never use `tailscale funnel`**, which publishes to the whole internet.
5. Pair the phone: `operon remote pair` on the PC shows a code that works once, for 10 minutes. Open the
   address on the phone and type it.

The PC must be on and awake.

## What the phone can do

Start a browser task (words and a start page), see runs started from a phone, watch steps and screenshots,
read the report, stop, pause, send a note, answer a question, say what to try after Operon gave up (or end that task), and say yes or no to a paused step.

It cannot see other runs or settings, take over, attach files, or use the file or shell tools (a run started
from a phone never can, also after you resume it on the PC). **A step that types a saved secret is approved on
the PC only**, and so is a step a trust rule blocks. As on the PC, a phone task's browser does not open
local or private addresses (localhost, home devices) unless the PC has `OPERON_BROWSER_ALLOW_PRIVATE=true`; with it
on, a phone task can open them and the phone sees the screenshots. At most 10 tasks a day start from a phone, in `risky` or `ask` mode, with the PC's cost and time
limits.

## Turn it off

- One phone: `operon remote list`, then `operon remote remove NAME`.
- Every phone: `operon remote remove --all`.
- All of it: `OPERON_REMOTE=off`, restart Operon, and `tailscale serve reset`.

A device key also stops working after 30 days; pair again.
