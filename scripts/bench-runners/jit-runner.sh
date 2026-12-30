#!/usr/bin/env bash
# One-job (just-in-time) runners for the benchmark VMs (KAN-195): the Windows desktop VM on Azure
# (Azure: no workflow uses it since KAN-287; `start windows` is kept for by-hand use) and
# the OSWorld VM on Google Cloud (KAN-224).
#
# The repo is public, so a lasting self-hosted runner could be handed any approved fork-PR workflow
# that asks for its label. Instead nothing lasting stays registered: each paid run mints a JIT runner
# under a label unique to that run (with a random suffix), which takes exactly one job and is deleted
# by GitHub when the job ends. A runner whose job never started stays registered, offline: an OSWorld one until the next run's `cleanup operon-osworld`, any other until `remove <label>` is run by hand.
#
#   bash jit-runner.sh cleanup <static-label>
#       run this BEFORE `start` (and before the VM is started: it proves the token can list and register runners).
#       List the registered runners once. Right after the listing worked, and before any delete, ask for a
#       registration token (and drop it unread) to prove the token can register runners; then delete the old lasting
#       runner that carries <static-label> and the leftovers of earlier runs on this VM (name starts with
#       "<static-label>-", offline, not busy). A failed delete only warns; a failed listing fails (so does one with
#       10000 or more runners, which cannot be read whole), before the probe; and a token that cannot register
#       runners fails before any delete.
#   bash jit-runner.sh start <linux|windows> <label>
#       mint the JIT config (no cleanup here: `cleanup` has run first, because generate-jitconfig registers the
#       new runner at once, offline, and it must not be taken for a leftover), hand the config to
#       the VM, then wait until the runner is online. Azure (VM_CLOUD=azure, the default):
#       az vm run-command runs the VM script and prints its output. Google Cloud (VM_CLOUD=gcp, linux
#       only): the script goes on the VM's metadata key operon-jit-script, the VM's operon-jit-watch
#       service runs it (infra/gcp/startup.sh), and the key is always removed again afterwards.
#   bash jit-runner.sh remove <label>   (by hand; no workflow calls it)
#       delete the runner named <label> if it is still registered (the job never started).
#
# Needs: GH_ADMIN_TOKEN (fine-grained token, this repo only, Administration read+write), GH_REPO
# (owner/name), and for `start` VM_NAME plus, on Azure, RESOURCE_GROUP and an `az` that is already
# signed in, or, on Google Cloud, GCP_ZONE, GCP_PROJECT and a `gcloud` that is already signed in.
# RUNNER_ONLINE_TIMEOUT / RUNNER_POLL_INTERVAL (seconds, default 300 / 10) tune the wait.
# The token and the config are secrets: never echo them, never put them in a command line.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${GH_REPO:?GH_REPO (owner/name) is required}"
: "${GH_ADMIN_TOKEN:?GH_ADMIN_TOKEN is required}"

# A private scratch dir (global: the EXIT trap runs after the functions have returned). The token
# goes to curl through a header file in it, so it is not in curl's command line.
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
chmod 700 "$tmp"
( umask 077; printf 'Authorization: Bearer %s\n' "$GH_ADMIN_TOKEN" > "$tmp/headers" )

# One GitHub API call: api METHOD PATH [JSON body]. -f makes an HTTP error a non-zero exit, and --max-time 30
# ends a call that hangs (one stuck request must not use up the wait for the runner).
api() {
  local method="$1" path="$2" body="${3:-}"
  local args=(-fsS --max-time 30 -X "$method" -H "@$tmp/headers"
              -H "Accept: application/vnd.github+json" -H "X-GitHub-Api-Version: 2022-11-28")
  if [ -n "$body" ]; then args+=(-H "Content-Type: application/json" -d "$body"); fi
  curl "${args[@]}" "https://api.github.com/repos/$GH_REPO/$path"
}

# Every registered runner, one JSON object per line: GitHub lists at most 100 a page, so read pages until a short one.
# Any failure fails the whole listing (return 1, with an ::error:: line): a failed call, a body with no runner list,
# or 10000 or more runners (100 full pages, so there may be more). A caller therefore never works from half a list.
# This runs inside $(...) where set -e is off, so every call's status is checked here by hand.
list_runners() {
  local page=1 out count
  while :; do
    out="$(api GET "actions/runners?per_page=100&page=$page")" || { echo "::error::could not list the runners (page $page)" >&2; return 1; }
    count="$(printf '%s' "$out" | jq -er '.runners | arrays | length')" || { echo "::error::GitHub returned no runner list (page $page)" >&2; return 1; }
    printf '%s\n' "$out" | jq -c '.runners[]' || { echo "::error::could not read the runner list (page $page)" >&2; return 1; }
    if [ "$count" -lt 100 ]; then return 0; fi
    if [ "$page" -ge 100 ]; then echo "::error::10000 or more runners: stopped at page $page, the list may not be complete" >&2; return 1; fi
    page=$((page + 1))
  done
}

# Delete every registered runner for which the jq filter $1 is true. The filter gets the runner as `.` and the
# string $2 as $s. The runners are listed ONCE; a failed listing fails this function (and so the script).
# An optional $3 is a command run once the list has been read and before the first delete.
delete_runners_where() {
  local filter="$1" arg="$2" before="${3:-}" runners ids id
  runners="$(list_runners)"
  # A runner the filter cannot read (say, labels: null) fails here with one clear line, not a raw jq error. `jq -n` +
  # `inputs` stops at the first error (plain jq goes on to the next line and can still exit 0).
  ids="$(printf '%s\n' "$runners" | jq -nr --arg s "$arg" "inputs | select($filter) | .id" 2>/dev/null)" \
    || { echo "::error::could not read the runner list" >&2; exit 1; }
  if [ -n "$before" ]; then "$before"; fi
  for id in $ids; do
    api DELETE "actions/runners/$id" >/dev/null || echo "::warning::could not delete runner $id (busy, already gone, or the token lacks Administration write)" >&2
  done
}

# Wait until the runner named $1 is online, so a runner that never came up fails here: the start job's own step then
# stops the VM at once, while the job already queued for this runner is cancelled or waits without a VM (KAN-471). The wait is real elapsed time ($SECONDS), so an
# overrun is at most one listing (each page call has --max-time 30).
wait_online() {
  local label="$1" found start="$SECONDS" elapsed sleep_for failed=0 list_rc
  local limit="${RUNNER_ONLINE_TIMEOUT:-300}" step="${RUNNER_POLL_INTERVAL:-10}"
  while :; do
    # A failed listing counts as "not online yet" for this poll (it stops at the failed page); the timeout still ends
    # the wait. The reason and the warning are shown the first time only.
    # The pages read before a failed one still count: a runner found online is online.
    list_rc=0
    found="$(list_runners 2>"$tmp/list.err" | jq -r --arg l "$label" 'select(.name == $l and .status == "online") | .id')" || list_rc=$?
    if [ -n "$found" ]; then
      echo "runner $label is online"
      return 0
    fi
    if [ "$list_rc" -ne 0 ]; then
      failed=$((failed + 1))
      if [ "$failed" -eq 1 ]; then
        cat "$tmp/list.err" >&2
        echo "::warning::could not list the runners; will try again" >&2
      fi
    fi
    elapsed=$((SECONDS - start))
    if [ "$elapsed" -ge "$limit" ]; then
      echo "::error::runner $label did not come online within ${limit}s ($failed listings failed)" >&2
      return 1
    fi
    sleep_for="$step"
    if [ "$sleep_for" -gt $((limit - elapsed)) ]; then sleep_for=$((limit - elapsed)); fi
    sleep "$sleep_for"
  done
}

check_label() {
  case "$1" in ("" | *[!a-z0-9-]*) echo "::error::runner label must be lowercase letters, digits and dashes" >&2; exit 1;; esac
}

# gcloud on the Google Cloud VM: gcp_instances VERB [ARGS...].
gcp_instances() {
  local verb="$1"; shift
  gcloud compute instances "$verb" "$VM_NAME" --zone "$GCP_ZONE" --project "$GCP_PROJECT" "$@"
}

# Google Cloud delivery: put the script on the metadata (from a file, so the config is never in a
# command line), wait for the runner, then always take the key off again: a failed removal fails too.
deliver_gcp() {
  local label="$1" rc=0
  gcp_instances add-metadata --metadata-from-file "operon-jit-script=$tmp/script" || rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "runner script is on the VM's metadata"
    wait_online "$label" || rc=$?
  fi
  if ! gcp_instances remove-metadata --keys operon-jit-script; then
    echo "::error::could not remove the runner script from the VM's metadata" >&2
    [ "$rc" -ne 0 ] || rc=1
  fi
  return "$rc"
}

start() {
  local os="$1" label="$2" cloud="${VM_CLOUD:-azure}" command_id template config out
  check_label "$label"
  : "${VM_NAME:?VM_NAME is required}"
  case "$cloud" in
    azure) : "${RESOURCE_GROUP:?RESOURCE_GROUP is required}" ;;
    gcp)
      : "${GCP_ZONE:?GCP_ZONE is required}" "${GCP_PROJECT:?GCP_PROJECT is required}"
      [ "$os" = linux ] || { echo "::error::VM_CLOUD=gcp takes linux only" >&2; exit 1; }
      ;;
    *) echo "::error::VM_CLOUD must be azure or gcp" >&2; exit 1 ;;
  esac
  case "$os" in
    linux)   command_id=RunShellScript;      template="$HERE/vm-linux.sh" ;;
    windows) command_id=RunPowerShellScript; template="$HERE/vm-windows.ps1" ;;
    *) echo "::error::os must be linux or windows" >&2; exit 1 ;;
  esac

  # 1. The JIT config: base64, valid for one job, tied to the unique label (runner group 1 = Default).
  config="$(api POST "actions/runners/generate-jitconfig" \
    "$(jq -nc --arg name "$label" '{name: $name, runner_group_id: 1, labels: [$name], work_folder: "_work"}')" \
    | jq -r .encoded_jit_config)"
  # Base64 only, so it is safe inside single quotes in the script below. Only a valid config is masked.
  case "$config" in ("" | null | *[!A-Za-z0-9+/=]*) echo "::error::GitHub did not return a usable JIT config" >&2; exit 1;; esac
  echo "::add-mask::$config"

  # 2. The VM's script is the template with the config and label put in front of it.
  if [ "$os" = linux ]; then
    printf "JIT_CONFIG='%s'\nRUNNER_LABEL='%s'\n" "$config" "$label" > "$tmp/script"
  else
    printf "\$JitConfig = '%s'\n\$RunnerLabel = '%s'\n" "$config" "$label" > "$tmp/script"
  fi
  cat "$template" >> "$tmp/script"

  if [ "$cloud" = gcp ]; then
    deliver_gcp "$label"
    return
  fi

  # az prints the script's output; the VM script ends with "operon-jit-runner-started" when it worked.
  out="$(az vm run-command invoke --resource-group "$RESOURCE_GROUP" --name "$VM_NAME" \
    --command-id "$command_id" --scripts "@$tmp/script" --query "value[].message" -o tsv)"
  echo "$out"
  case "$out" in (*operon-jit-runner-started*) ;; (*) echo "::error::the VM did not start the runner" >&2; exit 1;; esac

  # 3. Fail now if the runner does not come online.
  wait_online "$label"
}

# Right after the listing worked and before any delete, the probe proves the token can register runners
# (Administration write), which a read-only token cannot: it fails here, before any delete and before the VM starts,
# not at the mint after. The returned token is never read or printed.
prove_token_can_register() {
  api POST "actions/runners/registration-token" >/dev/null \
    || { echo "::error::the runner token cannot register runners (needs Administration: read and write)" >&2; exit 1; }
}

# The old lasting runner of earlier setups, and the offline leftovers of earlier runs on this VM. A one-job runner
# whose job never started is offline for good (the VM is stopped after the run, and only start-vm may read the admin
# token, so stop-vm cannot remove it). An online or busy one-job leftover is never touched. The old lasting runner
# with the static label is removed whatever its state (GitHub refuses a busy one, which only warns).
# This is safe only because one OSWorld run is on the VM at a time (the workflow's concurrency group, the benchmark
# matrix's max-parallel 1): a second run's live runner would look like a leftover while its job starts.
cleanup() {
  check_label "$1"
  delete_runners_where '((.labels | map(.name) | index($s)) != null)
    or ((.name | startswith($s + "-")) and .status == "offline" and ((.busy // false) | not))' "$1" prove_token_can_register
}

remove() {
  check_label "$1"
  delete_runners_where '.name == $s' "$1"
}

case "${1:-}" in
  start) [ $# -eq 3 ] || { echo "usage: $0 start <linux|windows> <label>" >&2; exit 2; }; start "$2" "$3" ;;
  cleanup) [ $# -eq 2 ] || { echo "usage: $0 cleanup <static-label>" >&2; exit 2; }; cleanup "$2" ;;
  remove) [ $# -eq 2 ] || { echo "usage: $0 remove <label>" >&2; exit 2; }; remove "$2" ;;
  *) echo "usage: $0 cleanup <static-label> | start <linux|windows> <label> | remove <label>" >&2; exit 2 ;;
esac
