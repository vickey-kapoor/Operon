"""KAN-323: replacing a Calc cell must not delete the rest of the sheet.

Exercise the real OSWorldExecutor on the free desktop container, with Docker
standing in for the OSWorld HTTP server.
"""

from __future__ import annotations

import io
import subprocess
import time

import pytest
from PIL import Image, ImageChops

from operon.environments.osworld import OSWorldExecutor
from operon.models.policy import ActionType, AgentAction

from .test_dialog_ok_capture import DockerExecTransport, docker_exec, docker_screenshot

pytestmark = pytest.mark.desktop_container

FILE = "/tmp/kan323.fods"
PROFILE = "/tmp/kan323-profile"
VALUES = [["11", "12", "13"], ["21", "22", "23"], ["31", "32", "33"]]

# A new LibreOffice profile otherwise opens a modal Tip of the Day on first launch.
PROFILE_CONFIG = """\
<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry">
 <item oor:path="/org.openoffice.Office.Common/Misc">
  <prop oor:name="ShowTipOfTheDay" oor:op="fuse"><value>false</value></prop>
 </item>
</oor:items>
"""

# Colour A1 so its centre can be located from the screen regardless of window placement.
FODS = """\
<?xml version="1.0" encoding="UTF-8"?>
<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
 xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
 xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
 xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0"
 xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
 office:version="1.2" office:mimetype="application/vnd.oasis.opendocument.spreadsheet">
 <office:automatic-styles>
  <style:style style:name="marked" style:family="table-cell">
   <style:table-cell-properties fo:background-color="#ff00ff"/>
  </style:style>
 </office:automatic-styles>
 <office:body><office:spreadsheet><table:table table:name="Sheet1">
  <table:table-row>
   <table:table-cell table:style-name="marked" office:value-type="string"><text:p>11</text:p></table:table-cell>
   <table:table-cell office:value-type="string"><text:p>12</text:p></table:table-cell>
   <table:table-cell office:value-type="string"><text:p>13</text:p></table:table-cell>
  </table:table-row>
  <table:table-row>
   <table:table-cell office:value-type="string"><text:p>21</text:p></table:table-cell>
   <table:table-cell office:value-type="string"><text:p>22</text:p></table:table-cell>
   <table:table-cell office:value-type="string"><text:p>23</text:p></table:table-cell>
  </table:table-row>
  <table:table-row>
   <table:table-cell office:value-type="string"><text:p>31</text:p></table:table-cell>
   <table:table-cell office:value-type="string"><text:p>32</text:p></table:table-cell>
   <table:table-cell office:value-type="string"><text:p>33</text:p></table:table-cell>
  </table:table-row>
 </table:table></office:spreadsheet></office:body>
</office:document>
"""


@pytest.fixture
def calc_cell(desktop):
    container = desktop.container
    configured = docker_exec(container, ["sh", "-c", f"mkdir -p {PROFILE}/user && "
                                                      f"cat > {PROFILE}/user/registrymodifications.xcu"],
                             stdin=PROFILE_CONFIG)
    assert configured.returncode == 0, configured.stderr.decode(errors="replace")
    written = docker_exec(container, ["sh", "-c", f"cat > {FILE}"], stdin=FODS)
    assert written.returncode == 0, written.stderr.decode(errors="replace")
    started = subprocess.run(
        ["docker", "exec", "-d", "-e", "DISPLAY=:1", container, "libreoffice",
         f"-env:UserInstallation=file://{PROFILE}", "--calc", "--norestore", "--nologo", FILE],
        capture_output=True, timeout=30, check=False,
    )
    assert started.returncode == 0, started.stderr.decode(errors="replace")
    try:
        # The whole test took about 36 s on CI (run 47900872662); this wait is a ceiling
        # that ends as soon as Calc shows, set at several times the measurement (KAN-211).
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            with Image.open(io.BytesIO(docker_screenshot(container))) as image:
                # Get the bounding box of the magenta cell background.
                r, g, b = image.convert("RGB").split()
                red = r.point(lambda v: 255 if v == 255 else 0)
                green = g.point(lambda v: 255 if v == 0 else 0)
                blue = b.point(lambda v: 255 if v == 255 else 0)
                mask = ImageChops.multiply(ImageChops.multiply(red, green), blue)
                box = mask.getbbox()
            if box and box[2] - box[0] > 20 and box[3] - box[1] > 8:
                yield (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
                return
            time.sleep(0.5)
        pytest.fail("Calc never displayed the marked A1 cell")
    finally:
        docker_exec(container, ["pkill", "-f", "[s]office.bin.*kan323-profile"])


async def _copy_grid(executor, container):
    # Explicitly select A1:C3 rather than relying on Calc's used-range selection.
    for key in ("ctrl+home", "shift+right", "shift+right", "shift+down", "shift+down", "ctrl+c"):
        result = await executor.execute(AgentAction(action_type=ActionType.HOTKEY, key=key))
        assert result.success, result.detail
    proc = docker_exec(container, ["xclip", "-o", "-selection", "clipboard"])
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    return [line.split("\t") for line in proc.stdout.decode().splitlines()]


async def test_clear_before_typing_preserves_other_calc_cells(desktop, calc_cell, tmp_path):
    x, y = calc_cell
    container = desktop.container
    executor = OSWorldExecutor("http://osworld.test", artifact_dir=tmp_path,
                               transport=DockerExecTransport(container))
    try:
        assert await _copy_grid(executor, container) == VALUES
        home = await executor.execute(AgentAction(action_type=ActionType.HOTKEY, key="ctrl+home"))
        assert home.success, home.detail
        result = await executor.execute(AgentAction(
            action_type=ActionType.TYPE, x=x, y=y, text="99",
            clear_before_typing=True, press_enter=True))
        assert result.success, result.detail
        assert await _copy_grid(executor, container) == [["99", "12", "13"], *VALUES[1:]]
    finally:
        await executor.aclose()
