"""Windows Agent Arena task machine provider (KAN-184): drive a WAA Windows 11 VM from pixels.

Windows Agent Arena (WAA, Microsoft) runs each task in a Windows 11 VM that exposes the same small
Flask server OSWorld's VM does (``GET /screenshot``, ``POST /execute``, port 5000). This provider
points Operon at one such VM (``OPERON_WAA_URL``, for example ``http://20.20.20.21:5000``) and reuses
``OSWorldExecutor`` with the Windows guest: input scripts run with ``python`` (not ``python3``), apps
start with ``cmd /c start``, and text pyautogui cannot type goes in through ``SendInput`` Unicode
events. The VM, task setup and scoring belong to WAA and are driven by ``evals/waa.py``; Operon's own
done-check is never the score.

Vision-only for now: the OSWorld tool runner and structure backend are Linux-only, so the provider
refuses to start with ``OPERON_TOOLS``, ``OPERON_STRUCTURE`` or ``OPERON_STRUCTURE_READ`` on, and never wraps a ``ToolExecutor``.
"""

from __future__ import annotations

import httpx

from operon.agent.structure import structure_enabled
from operon.agent.tools import enabled_tools
from operon.core.settings import get_settings
from operon.environments.base import EnvironmentProvider, ProviderCheck
from operon.environments.osworld import WINDOWS_GUEST, OSWorldExecutor


class WAAProvider(EnvironmentProvider):
    name = "waa"
    summary = "A Windows Agent Arena task VM reached at OPERON_WAA_URL (benchmark runs, KAN-184)."
    # Not the host: the loop must not wrap this executor in the host ToolExecutor (host files and shell).
    runs_on_host = False
    throwaway = True
    external_machine = True  # the VM is managed outside Operon: no guest agent, nothing booted (start budget 0)

    def __init__(self, *, url: str | None = None) -> None:
        self.url = (url if url is not None else get_settings().waa_url).strip().rstrip("/")

    def platform(self) -> str:
        return "windows"

    def check(self) -> ProviderCheck:
        if not self.url:
            return ProviderCheck(False, ("Set OPERON_WAA_URL to the Windows Agent Arena VM's server, "
                                         "for example http://20.20.20.21:5000.",))
        problems = []
        if get_settings().desktop_platform == "linux":
            problems.append("The waa environment is a Windows machine: set OPERON_DESKTOP_PLATFORM=windows "
                            "(linux would tell the model it is on a Linux desktop).")
        if enabled_tools():
            problems.append("The waa environment is vision-only for now: set OPERON_TOOLS=off "
                            "(its file and shell tools only work on an OSWorld Linux VM).")
        if structure_enabled():
            settings = get_settings()
            switches = [name for name, on in (("OPERON_STRUCTURE", settings.structure),
                                              ("OPERON_STRUCTURE_READ", settings.structure_read)) if on]
            problems.append(f"The waa environment is vision-only for now: set {' and '.join(f'{n}=off' for n in switches)} "
                            "(its control reader only works on an OSWorld Linux VM).")
        if problems:
            return ProviderCheck(False, tuple(problems))
        try:
            ok = httpx.get(f"{self.url}/screenshot", timeout=15, trust_env=False).status_code == 200
        except httpx.HTTPError as exc:
            return ProviderCheck(False, (f"The Windows Agent Arena VM at {self.url} did not answer ({exc}).",))
        return ProviderCheck(ok, () if ok else (f"The Windows Agent Arena VM at {self.url} did not return a screenshot.",))

    def build_executor(self):
        # No trusted_host: only a loopback VM may be sent a typed secret, as on OSWorld.
        return OSWorldExecutor(self.url, guest=WINDOWS_GUEST,
                               post_action_wait_s=get_settings().waa_post_action_wait_s)
