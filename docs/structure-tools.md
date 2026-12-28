# Structure tools (KAN-270)

Two extra tools for the model, off by default. `OPERON_STRUCTURE=on` turns both on.
`OPERON_STRUCTURE_READ=on` turns on `read_controls` alone (KAN-562): `act_on_controls` is not offered and is
refused if called, and the model is told to click the control on the screenshot with the normal pixel actions.

- `read_controls(max_controls)` lists the labelled controls on screen, one line each:
  `a12 button "Save" [focused] value="..." (x,y,w,h)`. Ids (a1, a2, ...) are made by Operon in the order
  the backend reports the controls. The list is cut at `max_controls` (default 150, at most 400; a whole-number float such as `150.0` is accepted) with a note.
  An empty list is a normal answer that says to use the screenshot.
- `act_on_controls(actions)` runs 1 to 20 actions in order, each `{id, op, value}`, where `op` is `click`,
  `type` or `select`. It stops at the first one that fails and says which ones ran. `type` accepts an empty
  value; the backend decides whether that clears the field. A `click` must not carry a `value` (refused).
  Any other argument in the call is dropped before it is saved.

The screen is still seen as pixels; the list is data the model asked for. Without a backend on the current
screen both tools answer "not available on this screen, use the screenshot".

## How a backend plugs in

Give the executor a `structure_backend` attribute (a `StructureBackend`, see `agent/structure/backend.py`):
`read()` returns a `StructureSnapshot` (a window fingerprint and `RawControl`s, each with an opaque handle
that stays the same for the same control) and `act(control, op, value)` does one thing. Backends never make
ids. `agent/structure/fake.py` is a scripted backend for tests. `ToolExecutor` finds the backend on the
executor it wraps at each call.

## Ids and re-lookup

The ids are only the model's names for the last read. Before each control is acted on, the runner reads the
screen again and looks the control up by its handle. It refuses, and sends nothing, if the window is not the
one the model looked at, the control is gone or matches twice, or it is disabled; the model is told to call
`read_controls` again. It also refuses a control whose role or label is not what the model read (same handle,
different control, as after a reorder). Each backend call is bounded (`READ_TIMEOUT_S` 15 s, `ACT_TIMEOUT_S` 20 s
in `runner.py`); a call that runs out is reported as `FAILED - timed out`, and a timed-out act is called
uncertain (it may have happened). A backend must not rely on cancellation for cleanup. A password or protected
field (role with "password", or a password/protected/secret state) never shows its value, and a backend must not
return one. After a call, if the window changed the ids are stale and the result says so;
otherwise they stay valid. Typed text is never put in a result, a note, a pause text or a summary (a note is replaced whole when the typed
value is shorter than 4 characters, since it cannot be taken out safely). The typed values do stay in the saved
action's `tool_args`, like the text of a TYPE action.

## Gates

Every structure action passes the gates a click does.

- The pre-execution gate sees the call as one tool action whose text names it without values:
  `act_on_controls: a12 click, a13 type`. It also sees one synthetic action per control the call names,
  worded from the model's last view: `act_on_controls: click a12 button "Delete account"`. So a confirm
  phrase, a deny phrase or a category rule matches the control's label, and the approval text lists every control
  (op, id, role, label; never a typed value) in every permission mode, including `ask`. A `select` is judged by
  the control's label and by the option it picks. Typed text is judged against the operator's deny and confirm
  phrases (not the risk categories: typing "send" is not sending); only the matched phrase is shown. A structure
  control acts on the page like a click, so a page off `OPERON_TRUST_ALLOW_DOMAINS` is a deny at this gate too.
  In `ask` mode the whole call needs approval once; `auto` skips confirmations (with `OPERON_INTENT_CHECK` on, a flagged call is checked against the request first). Deny rules block the call
  until a person approves it: an approved deny runs, as for any other action.
- Right before each control is acted on (after the re-read), the same check is run again on the label, option
  and typed text as they are now, and the stop check comes last. A control that the pre-execution gate judged
  and the person approved runs. Any other control that would need approval (in `ask` mode, any control the
  approval did not list, such as one that first appears in a batch's own `read_controls`) stops the call; nothing
  is sent for it. Without a check installed, no control is acted on ("no gate available").
- Secrets: the tool layer has no vault, so a `{{secret:NAME}}` placeholder in a `value` is refused before
  anything is done. For a password, use the normal type action on the field, which fills the secret.
- The file guard has nothing to do: these are not file tools.

Each call is saved like other tool calls (`tool_outputs` in `run.jsonl`).

## The OSWorld VM (KAN-273)

On an OSWorld VM the backend (`environments/osworld_structure.py`) reads the VM server's `GET /accessibility`
(the pyatspi tree as XML) and keeps the controls that are showing, have a size and are on screen. Buttons,
fields, links, checkboxes, combo boxes, menu items and tabs always count; labels and headings count when they
have text. The list is cut at 400 controls. The handle is the role, the name, up to three named ancestors and the control's place in the tree.
The window fingerprint is the names of the visible app windows plus a digest of every handle, so a new dialog,
or rows added, removed, reordered or renamed, make the old ids stale (a typed value or a focus change does not).
A control of a frame or dialog that is not the active window is left out when its centre lies inside the
active window, because the active window covers it there; which window is active is part of the fingerprint,
so bringing another window forward also makes the old ids stale. Popup menus and tooltips are always kept.
The tree is parsed with `defusedxml` after refusing DOCTYPE and ENTITY text and anything over 8 MB.
A VM without `/accessibility`, or one that errors or times out (15 s), gives a failed `read_controls` that says so.

`act_on_controls` does not send input itself. `click` and `select` become a click on the control's centre, and
`type` becomes one TYPE at the centre (focus and type together), on a text field only, since a TYPE clicks first, and only for text short enough to type well inside the 20 s action limit (about 250 plain characters; longer text goes through the normal type action), both through the OSWorld executor, so the visual
servo, the key checks and the secret rules still apply; a click on a blank spot is refused as usual. `select`
only clicks: it does not pick an option by name. The per-control trust gate runs on the host, as it does for
every other environment, because the OSWorld executor stays on the host. An AT-SPI `text` node counts as a text field only when it is editable. Coordinates are the VM's screen
pixels, which are the screenshot's pixels.

## Guest machines (KAN-273)

The Linux container's guest has the AT-SPI backend (KAN-272), so `read_controls` works there. The other guest
machines have no structure backend: the model gets "not available on this screen, use the screenshot".
`act_on_controls` is refused on every guest, because the host's per-control check cannot run inside it and a
control with no gate is refused.
