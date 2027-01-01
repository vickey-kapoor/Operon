# RFC 0005 — Start tasks from your phone, safely

| | |
|---|---|
| **Status** | Built behind `OPERON_REMOTE` (off by default); not yet tried from a real phone |
| **Created** | 2026-12-27 |
| **Story** | KAN-557 (epic KAN-549) |

## 1. In short

You start and follow browser tasks from your phone. Your PC is never opened to the internet. Two things must both be true
to get in: the phone is on your own private network, and you have paired that phone with Operon. It is off unless you
turn it on. Nothing here costs money to set up. Tasks use your model key, the same as on the PC.

## 2. Today

- The API listens on this machine only. `operon serve` refuses another address without `--allow-remote`.
- One API key opens everything: tasks, settings, run files, mouse and keyboard input. There is no expiry, no per-device
  key and no limit on wrong guesses.
- The server speaks plain HTTP, so on another network the key could be read in transit.

So `--allow-remote` is not a safe way to use a phone, and this design does not use it.

## 3. Who may connect

- **Private network: Tailscale.** You install it on the PC and the phone and sign in to the same account. Tailscale's
  `serve` command gives the PC an encrypted `https://` address that only your own devices can reach. Its public option,
  `funnel`, is never used. The [Personal plan](https://tailscale.com/pricing) is $0 for up to 6 users, for
  non-commercial use. No router setup and no open port.
- **Operon still listens on this machine only.** When remote tasks are on, it opens a second local port just for the
  phone, and `tailscale serve` points at that one. Everything arriving there is treated as remote. The normal port and
  its key stay as they are and are never forwarded.
- Not chosen: your home Wi-Fi only (useless away from home, needs our own certificates), or a public web address with a
  password (anyone on the internet can try it).

## 4. Sign-in

- On the PC, `operon remote pair` shows a code that works once, for 10 minutes. You type it on the phone.
- The phone gets its own long random key. The PC keeps only a hash of it. It stops working after 30 days, or sooner with
  `operon remote remove <name>`. `operon remote list` shows paired devices and when each was last used.
- The master API key does not work on the phone's port.
- Five wrong codes cancel the code. Repeated wrong keys are slowed down and logged.
- A second lock: Operon also checks the Tailscale login name that `serve` attaches to each request against the one you
  list in `OPERON_REMOTE_USER`. No setting, no remote access.

## 5. What a phone can do

Anything not listed here does not exist on the phone's port.

| Can | Cannot |
|---|---|
| Start a browser task (words and a start page) | Start a desktop task |
| See the list of runs started from a phone | See other runs, run files or downloads |
| Watch progress and step screenshots, read the report | Take over, click or type on the PC |
| Stop, pause, send a note, answer a question | See or change settings or keys |
| Say yes or no to a paused step (see 6) | Attach files, browse folders, use file or shell tools |

Phone tasks always run in `risky` or `ask` mode, never `auto`. They keep the PC's cost and time limits ($1 a task by
default) and cannot raise them. At most 10 tasks a day start from a phone.

With no dollar limit in force (`OPERON_MAX_TASK_USD=0`, or a model Operon has no price for), the phone's port is not
opened and no task starts from a phone.

## 6. What needs approval

- Starting a task from a paired phone needs no second yes on the PC.
- Risky steps (pay, send, delete and the rest of the trust gate's list) pause as they do today. You can say yes on the
  phone. The phone notice (`OPERON_PHONE_NOTIFY_URL`) already tells you when a run is waiting.
- **Typing a saved password or secret can only be approved on the PC.**
- So can a step a trust rule blocks (`deny`). The phone can still say no.

## 7. Off by default

`OPERON_REMOTE=off` is the default: no second port, no pairing, nothing changes. Turning it off again, or
`operon remote remove --all`, cuts every phone off.

## 8. What could still go wrong

- **A lost, unlocked phone** can start tasks until you remove it. Keep the phone's screen lock on.
- **Signed-in websites.** Operon's browser keeps your sign-ins (`OPERON_BROWSER_PROFILE`), so a phone task can act on
  those sites. Risky steps still pause.
- **Pages on your own network.** A phone task opens pages on the PC's own network (localhost, home devices) only
  when the PC has `OPERON_BROWSER_ALLOW_PRIVATE` on (KAN-356), just like a PC task; the phone then sees the
  screenshots.
- **Someone takes over your Tailscale account.** They still need a paired phone or a pairing code shown on your PC.
  Turn on two-step sign-in for that account.
- **Malware already on the PC** can do anything Operon can. This design does not protect against it.
- The PC must be on and awake.

## 9. Tests before it ships ($0)

A request with no key, a wrong key, an expired or removed key, the master key, or the wrong Tailscale login is refused.
A used or old pairing code is refused. Every route outside the table answers 404. With the setting off, no second port
is opened. A phone task cannot ask for `auto` or raise a limit.

## 10. Build order

1. Settings, pairing and the phone's port with its short route list.
2. A small phone page for the table in section 5.
3. A setup guide for Tailscale on Windows, then one try from your phone.
