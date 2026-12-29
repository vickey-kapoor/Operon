#!/usr/bin/env bash
# The browser of the sanity test's app tasks on the paid VM (KAN-605): Playwright's Chromium, for the operon-venv that
# setup.sh made, with the system libraries and fonts it needs.
#
# The VM (Debian 12, infra/gcp/startup.sh) has none of those and its runner user has no root. So the packages that are
# missing are fetched from the system's own signed apt sources and unpacked under $HOME/chromium-libs; nothing is
# installed. Chromium finds them through LD_LIBRARY_PATH and FONTCONFIG_FILE, written to $GITHUB_ENV for later steps.
# Idempotent. Free check: the Debian job of sanity-free.yml runs this, then the app tasks, with no root.
set -euo pipefail

venv="$HOME/operon-venv"
dir="$HOME/chromium-libs"
packages=(libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 libcups2 libxkbcommon0 libatspi2.0-0 libxcomposite1
  libxdamage1 libxfixes3 libxrandr2 libgbm1 libcairo2 libpango-1.0-0 libasound2 libdrm2 libdbus-1-3 libexpat1
  libfontconfig1 fonts-liberation fonts-dejavu-core)

root="$dir/root"
if [ ! -f "$dir/done" ]; then
  mkdir -p "$dir/lists/partial" "$dir/cache/archives/partial" "$dir/debs" "$root"
  apt=(apt-get -q -o "Dir::State::Lists=$dir/lists" -o "Dir::Cache=$dir/cache" -o Debug::NoLocking=1)
  "${apt[@]}" update
  # A dry run names what is missing, dependencies included; "download" checks each file against the signed lists.
  # Only new packages, never a newer version of an installed one: another libc6 on LD_LIBRARY_PATH breaks every program.
  plan="$("${apt[@]}" install --simulate --no-install-recommends "${packages[@]}")"
  mapfile -t missing < <(sed -n 's/^Inst \([^ ]*\) (.*/\1/p' <<<"$plan")
  if [ "${#missing[@]}" -gt 0 ]; then
    (cd "$dir/debs" && "${apt[@]}" download "${missing[@]}")
    for deb in "$dir"/debs/*.deb; do dpkg-deb -x "$deb" "$root"; done
  fi
  rm -rf "$dir/lists" "$dir/cache" "$dir/debs"
  cat > "$dir/fonts.conf" <<CONF
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <dir>$root/usr/share/fonts</dir>
  <dir>/usr/share/fonts</dir>
  <cachedir>$dir/font-cache</cachedir>
  <alias><family>sans-serif</family><prefer><family>Liberation Sans</family></prefer></alias>
  <alias><family>serif</family><prefer><family>Liberation Serif</family></prefer></alias>
  <alias><family>monospace</family><prefer><family>Liberation Mono</family></prefer></alias>
</fontconfig>
CONF
  touch "$dir/done"
fi

export LD_LIBRARY_PATH="$root/usr/lib/x86_64-linux-gnu:$root/lib/x86_64-linux-gnu"
export FONTCONFIG_FILE="$dir/fonts.conf"
if [ -n "${GITHUB_ENV:-}" ]; then
  printf '%s\n' "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" "FONTCONFIG_FILE=$FONTCONFIG_FILE" >> "$GITHUB_ENV"
fi

"$venv/bin/python" -m playwright install chromium
# Started once here, so a missing library stops the setup, before any step that spends money.
"$venv/bin/python" - <<'PY'
from playwright.sync_api import sync_playwright

with sync_playwright() as play:
    browser = play.chromium.launch()
    page = browser.new_page()
    page.set_content("<span id=a style='font:40px sans-serif'>Operon</span>")
    width = page.evaluate("document.getElementById('a').getBoundingClientRect().width")
    browser.close()
if width < 40:
    raise SystemExit(f"::error::Chromium draws no text here (width {width}): no fonts")
print("Chromium starts and draws text")
PY
