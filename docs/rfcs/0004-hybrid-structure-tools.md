# RFC 0004 — Hybrid agent: the model picks code, screen structure or pixels

| | |
|---|---|
| **Status** | Proposed (rules only; no code yet) |
| **Created** | 2026-12-09 |
| **Story** | KAN-269 (epic KAN-268; spec in Confluence, OPERON page 10485809) |
| **Related** | [RFC 0001](0001-cua-v2.md) (Move 7, reopened), [RFC 0002](0002-tool-action-channel.md), [`../architecture.md`](../architecture.md) |

> RFCs are design proposals, not implementation truth. The code and
> [`../architecture.md`](../architecture.md) stay authoritative.

## 1. Summary

Operon gets a third way to act. Today it clicks on pixels and can use files and a shell
(RFC 0002). This RFC adds **screen structure**: the model can read the controls on screen and
act on them by id, several in one call. The model picks the way that fits each step. Pixels stay
the default and the fallback, for any app that shows little structure.

## 2. The rule (replaces "pixels only")

1. Three ways to act: code (files, and shell when `OPERON_TOOLS=all`), structure (read controls, act by id), pixels.
2. The model picks per step. The loop never picks for it and never replaces its action (thin harness, KAN-183).
3. Pixels are the fallback. With structure off, or when an app shows none, nothing changes.
4. Every action, by any way, goes through the same safety gates (the list in `CLAUDE.md`, for example the trust
   gate, file guard, permission modes, confidence gate, step budget and secret-type gate) and the same run logs as a click.
   The visual servo applies to an act-by-id unless KAN-270 decides otherwise and writes it back here.
5. Structure is model-called tools only. It is read inside the tools and their backends
   (browser page structure, Linux AT-SPI, Windows UIA), kept outside the folders that
   `tests/test_invariants.py` scans. Policy, loop and prompts never read it themselves.
6. It ships behind an env flag that starts off (new setting, `.env.example` and `Settings` updated in the
   story that adds it). Making hybrid the default waits for a measured run.

## 3. Tools (built in later stories)

Two tools: read the controls on screen, and act on them by id (a batch of acts in one call).
KAN-270 builds the interface and gates on a fake screen; KAN-271 (browser), KAN-272 (Linux),
KAN-273 (OSWorld VM) and KAN-275 (Windows) add the backends; KAN-274 logs which way each step went.

## 4. Why this is not a rejected idea

RFC 0001 Move 7 declined DOM/accessibility *grounding assist*, a hidden signal used to make
clicks land. This RFC differs: the model asks for structure as a tool, sees the answer, and chooses;
nothing is injected into perception or silently re-targets a click. The 2026-11-11 pixels-only
decision is replaced by Vickey on 2026-11-27 (option A in the spec). OSWorld fails that a named control, a settings file or a shell
command would fix directly are the evidence.

## 5. Not in scope

Mixing models (a cheap model only for finding things on screen), and making hybrid the default.
