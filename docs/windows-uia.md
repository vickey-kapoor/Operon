# Windows UI Automation structure backend (KAN-275)

With `OPERON_STRUCTURE=on` (or `OPERON_STRUCTURE_READ=on`, reading only) on Windows, the desktop executor gives the structure tools
(`read_controls`, `act_on_controls`) a backend built on Windows UI Automation. It is off by
default, and the model still sees pixels; the control list is extra data it asks for.

Install (optional, not in `pyproject.toml` or `uv.lock`): `pip install uiautomation`.
Without it, or off Windows, reading controls fails with a clear "unavailable" error.

What it reads: the foreground window's labelled controls (buttons, fields, links, checkboxes,
combo boxes, menu items, tabs...), with state, screen-pixel bounds and options. It skips
offscreen nodes and nodes with no name and no value, and stops at 200 controls (marked
truncated) or after 2,000 tree nodes (not marked). Password fields never report their value.

What it does: click calls the control's Invoke pattern, type sets its value, select picks a
named option. If a control has no such pattern, the result says so and the model falls back to
pixels; the backend never sends a pixel click itself.

Reads and actions run on one dedicated worker thread (COM started once there and kept up), not on the API's event loop, because a UIA control only works on the thread that made it. A control's handle includes its UIA runtime id, so a row that moves after a removal is refused rather than mistaken for another.

Limits: tested offline against a fake driver only; the real driver (`UiaPywinDriver` in
`src/operon/executor/windows_uia.py`) has not been run on a live Windows desktop here.
