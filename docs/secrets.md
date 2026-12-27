# Secrets the model can type without seeing them (KAN-103)

Experimental, off by default: `OPERON_SECRETS=on`.

You store a password once. The model writes `{{secret:NAME}}` as the text of a type action, and
the executor swaps in the real value at the last moment, inside its type call. The model, the
run files, the logs and the live view only ever hold the placeholder.

```
operon secrets set bank_pw     # asks for the value (hidden, twice); never a command-line argument
operon secrets list            # names only
operon secrets rm bank_pw
```

Names are 1 to 64 letters, digits, `_` or `-`.

## Model API keys (KAN-186)

Separate from the vault above: your model keys (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY` and so on, and the experimental Windows 365 tokens `W365_GRAPH_TOKEN` and `W365_GUEST_TOKEN`) can live
in the operating system's credential store instead of a plain-text `.env`. On Windows that is Credential
Manager. macOS uses Keychain, and desktop Linux its own keystore when `OPERON_KEYRING=on` and the Python
`keyring` package finds one; a headless Linux box has none and falls back to environment variables and `.env`.

```
operon keys set GEMINI_API_KEY   # asks for the value (hidden, twice)
operon keys list                 # where each key comes from; never values
operon keys rm GEMINI_API_KEY
operon keys import               # copy the keys in this folder's .env into the store
```

For these key names the real environment now also beats `.env` in `operon serve` and the API (before, `.env` won
there), so a stale Windows user environment variable would win over what you stored; check with `operon keys list`.
On macOS, Keychain may ask you to allow access to an item that a different Python stored.

`import` never edits `.env`: it prints the names to delete by hand. Order, first match wins: real
environment variables, the credential store, the working folder's `.env`, `~/.operon/operon.env`. A
blank environment variable counts as unset. A real environment value always wins, whatever `OPERON_KEYRING` says.

`OPERON_KEYRING` is `auto` (the default), `on` or `off`. `auto` reads the store on Windows and macOS only: Linux's
Secret Service can wait on an unlock prompt with no timeout, so on Linux set `OPERON_KEYRING=on` to use it.
`off` never reads the store. `operon keys set`, `rm` and `import` follow the same rule and say so when the store is off.

## Where values are stored

One file per secret under `~/.operon/secrets/` (the `OPERON_CONFIG_DIR` folder).

- **Windows:** each value is encrypted with DPAPI (`CryptProtectData`, current-user scope, no
  prompt). Another Windows user, or a copy of the file on another machine, cannot read it. Any
  program running as you can.
- **Linux and macOS:** the file has mode `0600` in a `0700` folder. **It is not encrypted at
  rest.** Anyone who can read your files (root, a backup, a stolen disk) can read it. Use
  full-disk encryption, or do not store secrets there.

## What the model sees

With the flag on and at least one secret stored, every step carries an advisory hint (source
`secrets`) naming the available secrets and the `{{secret:NAME}}` syntax, and telling the model
never to ask the user to reveal a secret. No value is ever in a prompt.

## Where the value is filled in

Every executor that types does the swap in a local variable and leaves the `AgentAction` as it
was, so nothing that records the action can hold the value:

| Executor | Behaviour |
|---|---|
| Browser (`NativeBrowserExecutor`, batch children included) | swaps before the focus click; types the value |
| Windows desktop (`DesktopExecutor`) | same, typed with `SendInput` (`KEYEVENTF_UNICODE`, surrogate pairs handled): **never the clipboard** |
| Linux desktop (`LinuxDesktopExecutor`) | typed key by key with `pyautogui.write`, any length, never the clipboard. A secret with a character that has no key (an accent, a newline, an emoji) **fails closed** before any click |
| Remote guest (Windows Sandbox, Linux container) | the **host** swaps, because the guest has no vault; the value crosses to the guest over the token-protected HTTP connection. That connection is plain HTTP, so it is sent only to loopback (the container) or to the exact guest address the provider reported (the Sandbox's host-only IP); any other address, private ranges included, fails the action. The Sandbox provider accepts the address its guest wrote to `ready.json` only if it is a loopback, private or link-local IP literal; otherwise secrets fail closed. The request carries a `secret_filled` marker so the guest types the text as it is (no second placeholder lookup, no clipboard) and masks it in its reply. The host also masks the reply and puts the original action back before the loop sees it |
| OSWorld VM | the value goes only into the command sent to the VM (`pyautogui.write`); non-ASCII text is typed through a remapped keycode (never the clipboard); text that holds a secret and a non-ASCII character fails closed |

On the OSWorld machine a secret fails closed, before any click, whenever the text holds a character with no key (an accent, an emoji): a secret with such a character, or an ASCII secret in text with one elsewhere (type the secret on its own).

A secret never goes through the clipboard (no Win+V history, no cloud clipboard). As a second guard,
`read_clipboard` output is masked against every secret typed in the run.

An unknown name fails the action with `unknown secret NAME` and types nothing (no focus click
either). A bad name fails the same way.

**With the flag off, a placeholder fails the action ("secrets are off") instead of being typed.**
Typing the literal text `{{secret:pw}}` into a password field would silently submit a wrong
password, and could lock an account.

The human takeover typing during a takeover is not the model's action and is not substituted.

## Approval

Typing a secret always needs a person. The trust gate answers CONFIRM (category `account`, reason
"typing a secret needs approval") for every type action, batch children included, that uses a
placeholder, in **every** permission mode: `ask`, `risky` and `auto` all pause. `auto` mode cannot
skip it. The one exception: if `OPERON_TRUST_ALLOW_DOMAINS` is set and the current page's host is
on it, the secret is typed without a pause (an operator who allowlisted a login site has already
said where passwords may go). A desktop app has no page, so it always pauses. The approval
request shows the placeholder and, in a browser, the host the page is on (read even with no allowlist; "on an unknown site" when the URL cannot be read), never the value. A desktop app shows no site. In a batch, the leaf that types the secret is always the one the approval describes. When earlier steps of the batch run first (a navigation, a click) the shown host is only the page at approval time, so the text says it is re-checked before typing: right before the secret is typed the page is read again, and if its host is not the one that was shown (or none was known) the batch stops before that step, nothing is typed, and the model's next turn gets the secret type gated again with the right site. This holds with or without an allowlist, in the thin and full harness. The same re-check covers a single secret type: if the page moved to another host while the run waited for approval, the run pauses again naming the new host instead of typing. A policy-blocked (DENY) action that also types a secret names the secret and site in its text too. A desktop app has no page, so none of these host checks apply there.

With the trust gate off (`OPERON_TRUST_GATE=off`, as in the benchmarks) a secret type **fails** with
"secrets need the trust gate on", so a secret is never typed with no approval step at all.

## Limits: read these

- **Screenshots show whatever the app renders.** Password fields are masked by the application,
  so the screenshot shows dots. A **plain text field shows the value**, and that screenshot goes
  to the model, is saved in the run folder, and appears in the live view. Only type secrets into
  fields the app masks. Operon cannot tell a masked field from a plain one.
- An app that echoes a password somewhere else (a "show password" toggle, an error message, a URL)
  puts it on screen the same way.
- The model can press a "show password" control itself. Keep `ask` mode for sensitive sites.
- Values live in memory while a type runs, and the executor keeps the values typed in a run for its
  clipboard mask until that run is cleaned up (or the executor closes). They never go on the clipboard.
- On an OSWorld VM the value is part of the `python3 -c` command sent to the VM, so it appears in
  that process's argv (visible to other processes on the VM while it runs). The VM URL
  (`OPERON_OSWORLD_URL`) must be loopback, or a secret type fails.
- The guest process (sandbox or container) holds the value while it types.
- The vault is only as safe as your user account. It is not a replacement for a password manager.

## Run downloads are cleaned (KAN-103)

`GET /observer/api/export/{run_id}` returns a cleaned zip by default. In every text file, each stored vault value
(read even when `OPERON_SECRETS` is off), the values of the secret settings (model keys, `API_KEYS`, the webhook
URL and the phone topic URL, and each header value in `OPERON_BROWSER_EXTRA_HEADERS`; a header value under 6 characters is not masked),
`Authorization` and `Bearer` values, `user:pass@host` URLs and common key shapes become `[secret]`.
Screenshots of a step that typed a `{{secret:NAME}}` placeholder, and the before screenshot of the step after it,
are left out, and so are every recording, files you gave the task and other binary files. A step that typed into a password or
payment card field, or typed a card number, is treated the same way. When a run ends, those screenshots and the
run's recordings are also deleted from disk (KAN-552). If a stored secret cannot
be read, the download is refused (409). `export_manifest.json` at the zip root lists each dropped file with the
reason. The `after` screenshot of the step right after a secret step is kept (only its before shot is dropped), so it can still show what the typing left on screen. The limit above still holds: other screenshots can show a value that an app displayed, so look before you
share. `?raw=true` returns the unfiltered bundle for your own use.

### What is and isn't covered

Masked in text files, by stored value: the raw value and its JSON-escaped, URL-encoded (percent, plus, either hex case,
any `%XX` written for a character), HTML (named and numeric), `repr()` and base64 forms. A value over 1 KB gets only
the cheap forms (raw, JSON, URL in both hex cases, HTML, base64), not the per-character pattern.

Masked by shape, for secrets Operon does not store: Authorization and Proxy-Authorization values of any scheme (the
whole value), `X-Api-Key` and similar single-token headers, `Cookie` and `Set-Cookie` values, `user:pass@` URLs,
`Bearer` and `Basic` tokens, URL query values (`key`, `token`, `access_token`, `refresh_token`, `id_token`,
`client_secret`, `password`, `pwd`, `sig`, `code`), `curl -u user:pass`, `aws_secret_access_key`, PEM private key blocks,
Google `ya29.` tokens, AWS access key ids, JWTs and common API key prefixes. In JSON, the value of a key named exactly
`password`, `passwd`, `api_key`, `apikey`, `access_token`, `refresh_token`, `id_token`, `client_secret`, `secret` or
`token` (any case) is masked whole, and so is a header stored as `{"name": ..., "value": ...}` or as a pair.

Not covered: a plain `password: x` or `password=x` line in text (only JSON keys and URL queries are matched), a `Bearer` value under 8 characters, a value encoded twice (double URL encoding), a value whose letters changed case, a value split across
lines or fields, a secret that only appears in a screenshot (see above), and any secret with no stored value and no
known shape. The shape rules favour masking: they can hide a harmless word that looks like a header value.
