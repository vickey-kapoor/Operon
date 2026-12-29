# RFC 0006: a stronger model for one step when a run is going wrong (KAN-574)

Status: built behind `OPERON_STUCK_MODEL`, empty (off) by default. Not tried against real Gemini yet.

## What it does

`OPERON_STUCK_MODEL` names a Gemini model, for example `gemini-3.8-flash`. The next step asks that model when:

- 2 checks in a row did not pass, or
- the progress tracker reports a new loop (no note is sent; `OPERON_LOOP_FLAG` is not needed).

When a person answers or corrects the run (a resume, a correction or a message), the count of failed checks starts
over and a stronger step still due is dropped.

After that one step the run goes back to the normal model. The stronger step's own result is not counted, so two
steps running never use it. The conversation is the same one; only the model id of the API call changes.

This is in line with "improve what the model sees, not rules around it" in one sense only: no action of any model
is replaced, retried or blocked, and every safety gate applies as before. It does choose who is asked, so it stays
off by default.

## Limits of "going wrong"

In the thin harness a failed check is mostly an action that failed to run, or a done that a done check or proof sent
back. A click that runs and does nothing passes. Only the loop flag catches that.

- A reply with words only counts as whatever its check says (normally a pass).
- A step whose screen could not be read, or a blocked request, ends the run as before; nothing to escalate.
- A step stopped by a gate keeps its place: the approved calls run later with no model call, and their result
  belongs to the stronger step. A process restart forgets the count and any step still due.

## When a call fails

Only which model is asked changes here. When a call ends in a timeout, no other model is asked: the timed-out call
may be billed and is not counted against the dollar cap, so the step fails as it does without this feature. (The HTTP
client still retries a timeout itself. If a later try fails another way, the fallbacks below apply.)

1. The stronger call fails with an API error (not a block or a timeout): the normal model is asked for that step.
2. Later, a normal call fails with an HTTP 400 while the history holds a stronger model's turn: it is tried once
   more with the thought signatures of those turns replaced by `skip_thought_signature_validator`, which Google
   documents for history from another model, as a last resort. The replacement is kept only if the retry works.

Whether real Gemini accepts one model's thought signatures from another is **not checked** (it needs a paid run). A
Google forum thread reports a 400 after switching models and back. Also not checked: that the stronger model
accepts the computer use tool in the configured environment and the configured thinking level. If it does not,
fallback 1 applies on each escalation.

## Money and records

Calls are priced at the model that was called, and the run's dollar cap is unchanged (not raised). A model that is
not a Gemini model with a catalog price is refused at startup, since it would count $0 against the cap. A billed call
that failed is added to the step's usage record, which keeps the name of the model that answered.

Each step's usage file names its model. The run also keeps `stuck_model_steps`, one
`{step, model, reason, fell_back}` per step that asked the stronger model (`reason` is `failed_checks` or `loop`), in
`state.json` and `efficiency.json`.

Only the `computer_use` backend does this (browser and desktop). With `backend=model` the setting does nothing and a
warning is logged.

## Next (not in this change)

A same-task comparison with and without the setting. It is a paid run and needs Vickey's OK.
