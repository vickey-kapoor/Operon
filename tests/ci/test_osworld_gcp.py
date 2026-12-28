"""The OSWorld runner on Google Cloud (KAN-224): the workflow, the CI check of infra/gcp and the VM's startup script.

Offline: the workflow files, the Terraform files and the shell scripts are read as text; nothing calls Google Cloud.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
INFRA = ROOT / "infra" / "gcp"
GCP_AUTH = "google-github-actions/auth@9f7340860df7cdfaba9f643d21e26ff0024a5e77"


# Every workflow that runs a benchmark on the VM, or starts or stops it (KAN-511).
VM_FILES = ["osworld-bench.yml", "osworld-v2-bench.yml", "waa-bench.yml", "osworld-full-bench.yml",
            "sanity.yml", "osworld-vm-start.yml", "osworld-vm-stop.yml"]


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _uses(job: dict) -> list[str]:
    return [step["uses"] for step in job["steps"] if "uses" in step]


def _runs(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_the_shared_start_and_stop_name_the_same_machine() -> None:
    (start,) = _workflow("osworld-vm-start.yml")["jobs"].values()
    (stop,) = _workflow("osworld-vm-stop.yml")["jobs"].values()
    machine = {
        "VM_NAME": "${{ vars.OSWORLD_VM_NAME || 'operon-osworld' }}",
        "GCP_ZONE": "${{ vars.OSWORLD_GCP_ZONE || 'us-central1-a' }}",
        "GCP_PROJECT": "${{ vars.GCP_PROJECT_ID || 'propane-cubist-479515-c5' }}",
    }
    for job in (start, stop):
        assert {key: job["env"][key] for key in machine} == machine
    assert (start["timeout-minutes"], stop["timeout-minutes"]) == (25, 15)


@pytest.mark.parametrize("file", VM_FILES)
def test_the_osworld_workflow_no_longer_uses_azure(file: str) -> None:
    text = (WORKFLOWS / file).read_text(encoding="utf-8")
    assert "azure/login" not in text
    assert "AZURE_" not in text
    assert "operon-linux" not in text
    for job in _workflow(file)["jobs"].values():
        if "uses" in job:
            continue
        assert not re.search(r"(^|\s)az\s", _runs(job)), job.get("name")


@pytest.mark.parametrize("file", ["osworld-vm-start.yml"])
def test_start_vm_signs_in_to_google_cloud_and_starts_the_vm_before_the_runner(file: str) -> None:
    job = _workflow(file)["jobs"]["start-vm"]
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert GCP_AUTH in _uses(job)
    auth = next(step for step in job["steps"] if step.get("uses", "").startswith("google-github-actions/auth@"))
    assert auth["with"] == {
        "workload_identity_provider": "${{ vars.GCP_WORKLOAD_IDENTITY_PROVIDER }}",
        "service_account": "${{ vars.GCP_SERVICE_ACCOUNT }}",
    }
    runs = [step.get("run", "") for step in job["steps"]]
    clear = next(i for i, run in enumerate(runs) if "remove-metadata" in run)
    start = next(i for i, run in enumerate(runs) if "gcloud compute instances start" in run)
    runner = next(i for i, run in enumerate(runs) if "jit-runner.sh start linux" in run)
    assert clear < start < runner  # a stale runner script is gone before the VM boots
    runner_env = job["steps"][runner]["env"]
    assert runner_env["VM_CLOUD"] == "gcp"
    assert int(runner_env["RUNNER_ONLINE_TIMEOUT"]) >= 600  # a first boot installs Docker and the runner
    assert job["env"]["VM_NAME"] == "${{ vars.OSWORLD_VM_NAME || 'operon-osworld' }}"
    assert {"GCP_ZONE", "GCP_PROJECT"} <= set(job["env"])
    # The admin token is on the runner step only.
    assert "secrets." not in str(job["env"])
    assert all("secrets." not in str(step.get("with", "")) for step in job["steps"])


@pytest.mark.parametrize(("file", "stop_if", "memlog_if"), [
    ("osworld-vm-stop.yml", "${{ always() }}", "inputs.dry_run != 'true' && inputs.show_memory_log == 'true'"),
])
def test_stop_vm_always_stops_the_vm_and_clears_the_runner_script(file: str, stop_if: str, memlog_if: str) -> None:
    job = _workflow(file)["jobs"]["stop-vm"]
    assert job["if"] == stop_if
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    assert _uses(job)[0] == GCP_AUTH  # sign in first, before anything that could fail
    runs = [step.get("run", "") for step in job["steps"]]
    stop = next(i for i, run in enumerate(runs) if "gcloud compute instances stop" in run)
    clear = next(i for i, run in enumerate(runs) if "remove-metadata" in run)
    assert stop < clear  # stopping comes before anything that is only cleanup
    # KAN-289: no checkout and no runner removal here; the admin token is a paid-runs secret that only start-vm reads.
    assert not any(step.get("uses", "").startswith("actions/checkout@") for step in job["steps"])
    assert "RUNNER_ADMIN_TOKEN" not in json.dumps(job) and "jit-runner.sh" not in json.dumps(job)
    assert "suspend" not in "\n".join(runs)
    # The memory log is shown only when no job on the VM (OSWorld, OSWorld 2.0, the WAA image, WAA) succeeded, never fails the job,
    # and only shows tagged lines.
    memlog = next(step for step in job["steps"] if "get-serial-port-output" in step.get("run", ""))
    assert memlog["if"] == memlog_if
    assert memlog["continue-on-error"] is True
    assert "grep -o 'operon-memlog: .*'" in memlog["run"]


@pytest.mark.parametrize("file", VM_FILES)
def test_the_workflow_never_echoes_metadata_or_uses_gcloud_debug_flags(file: str) -> None:
    text = (WORKFLOWS / file).read_text(encoding="utf-8")
    assert "--log-http" not in text and "--verbosity" not in text
    assert "operon-jit-script=" not in text  # only jit-runner.sh puts the script on, from a file
    assert "setup-gcloud" not in text  # gcloud is already on ubuntu-latest


def test_ci_validates_the_terraform_with_pinned_versions() -> None:
    job = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))["jobs"]["terraform"]
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@") and checkout["with"]["persist-credentials"] is False
    setup = next(s for s in job["steps"] if s.get("uses", "").startswith("hashicorp/setup-terraform@"))
    assert setup["uses"] == "hashicorp/setup-terraform@dfe3c3f87815947d99a8997f908cb6525fc44e9e"
    assert setup["with"]["terraform_version"] == "1.17.2"
    runs = _runs(job)
    assert "terraform fmt -check -recursive infra" in runs
    for root in ("infra/gcp/bootstrap", "infra/gcp"):
        assert f"terraform -chdir={root} init -backend=false" in runs
        assert f"terraform -chdir={root} validate" in runs
    assert "apply" not in runs and "plan" not in runs
    assert "secrets." not in str(job)


@pytest.mark.parametrize("root", [INFRA, INFRA / "bootstrap"])
def test_terraform_pins_the_provider_and_commits_its_lock_file(root: Path) -> None:
    tf = "\n".join(path.read_text(encoding="utf-8") for path in sorted(root.glob("*.tf")))
    assert 'version = "= 8.12.0"' in tf
    lock = (root / ".terraform.lock.hcl").read_text(encoding="utf-8")
    assert 'version     = "8.12.0"' in lock


def test_the_vm_has_no_identity_takes_nothing_in_and_ignores_the_runner_script() -> None:
    main = (INFRA / "main.tf").read_text(encoding="utf-8")
    assert "service_account" not in main.replace("# No service_account block", "")
    assert 'desired_status = "TERMINATED"' in main
    assert 'ignore_changes = [desired_status, metadata["operon-jit-script"]]' in main
    assert 'block-project-ssh-keys = "TRUE"' in main and 'enable-oslogin         = "TRUE"' in main
    assert "enable_nested_virtualization = true" in main
    assert "max_run_duration" in main and 'instance_termination_action = "STOP"' in main
    assert 'network_tier = "STANDARD"' in main
    # The only firewall rule denies everything coming in.
    assert main.count('resource "google_compute_firewall"') == 1
    assert "allow {" not in main
    assert 'replace(file("${path.module}/startup.sh"), "\\r\\n", "\\n")' in main


def test_only_the_shared_start_and_stop_on_main_of_this_repo_can_sign_in() -> None:
    iam = (INFRA / "iam.tf").read_text(encoding="utf-8")
    variables = (INFRA / "variables.tf").read_text(encoding="utf-8")
    assert 'assertion.repository_id == \\"${var.github_repository_id}\\" && assertion.ref == \\"refs/heads/main\\"' in iam
    assert '"1177308224"' in variables
    for file in ("osworld-vm-start.yml", "osworld-vm-stop.yml"):
        assert f'"vickey-kapoor/Operon/.github/workflows/{file}@refs/heads/main"' in variables
    assert "osworld-bench.yml@refs" not in variables  # it signs in nowhere itself (KAN-511)
    member = iam.split('resource "google_service_account_iam_member" "osworld_ci_wif" {')[1].split("\n}")[0]
    assert "for_each           = var.github_workflow_refs" in member
    assert "attribute.workflow_ref/${each.value}" in member
    assert "moved {" not in iam  # the KAN-511 move was applied on 2026-12-24
    # A called run (benchmark.yml) maps job_workflow_ref; a run started directly falls back to workflow_ref.
    assert '"attribute.workflow_ref" = "\\"job_workflow_ref\\" in assertion ? assertion.job_workflow_ref : assertion.workflow_ref"' in iam
    # The CI identity gets the VM operator role on the instance only, never a project-wide compute role.
    assert 'resource "google_compute_instance_iam_member" "osworld_ci_operator"' in iam
    assert "roles/compute." not in iam and "roles/owner" not in iam and "roles/editor" not in iam
    operator = re.search(r'"osworld_operator" \{.*?permissions = \[(.*?)\]', iam, re.S)
    assert operator is not None
    assert sorted(re.findall(r'"([a-zA-Z.]+)"', operator.group(1))) == [
        "compute.instances.get",
        "compute.instances.getSerialPortOutput",
        "compute.instances.setMetadata",
        "compute.instances.start",
        "compute.instances.stop",
    ]
    # An existing pool and provider are imported only when asked, never by default.
    assert 'default     = false' in variables.split('variable "import_existing_wif"')[1]


def test_the_startup_script_checks_the_runner_and_never_prints_the_runner_script() -> None:
    script = (INFRA / "startup.sh").read_text(encoding="utf-8")
    assert "\r" not in script
    assert "RUNNER_VERSION=2.338.2\n" in script
    assert "RUNNER_SHA256=baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40\n" in script
    assert 'sha256sum -c' in script
    # No lasting registration on the VM.
    assert "config.sh" not in script and "svc.sh" not in script
    # Memory log: command names only, never process arguments.
    assert re.findall(r"ps -eo \S+", script) == ["ps -eo rss,comm"]
    # The watcher keeps the script in a private file and never cats or echoes it.
    assert "umask 077" in script
    assert 'cat "$STATE/body"' not in script and 'cat "$script"' not in script
    # The units that act on their own are started at the end of the script and never enabled.
    for unit in ("operon-jit-watch.service", "operon-idle-off.timer"):
        assert f"systemctl restart {unit}" in script
        assert f"enable {unit}" not in script and f"enable --now {unit}" not in script
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "infra/**/*.sh text eol=lf" in attributes


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash")
def test_the_startup_script_and_its_helpers_parse() -> None:
    script = (INFRA / "startup.sh").read_text(encoding="utf-8")
    docs = re.findall(r"<<'EOF'\n(.*?)\nEOF\n", script, re.S)
    helpers = [doc for doc in docs if doc.startswith("#!/bin/bash")]
    assert len(helpers) == 3  # memlog, jit-watch, idle-off
    for code in (script, *helpers):
        result = subprocess.run(["bash", "-n"], input=code, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr


def test_every_terraform_plan_file_the_readme_writes_is_git_ignored() -> None:
    """KAN-311: a plan can hold secrets, so each file the README tells you to write stays out of git."""
    readme = (INFRA / "README.md").read_text(encoding="utf-8")
    paths = []
    for line in readme.splitlines():
        chdir = re.search(r"-chdir=(\S+)", line)
        out = re.search(r"(?<![\w-])-out[=\s]+(\S+)", line)  # `-out file` and `-out=file`
        if out:
            # The README runs its commands from the repo root, so with no -chdir the file lands there.
            paths.append(f"{chdir.group(1)}/{out.group(1)}" if chdir else out.group(1))
    assert len(paths) >= 2, paths
    for path in [*paths, "infra/gcp/any-name.tfplan"]:
        result = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT, check=False)
        assert result.returncode == 0, f"{path} is not git-ignored"


def _strip_tf_comments(raw: str) -> str:
    """``raw`` without Terraform comments. One pass: a quoted string is kept whole (it may hold "#" or "/*"); a "#"
    or "//" line comment and a /* */ block comment are dropped."""
    return re.sub(
        r'"(?:\\.|[^"\\\n])*"|(?:#|//).*$|/\*[\s\S]*?\*/',
        lambda m: m.group(0) if m.group(0).startswith('"') else "",
        raw,
        flags=re.M,
    )


def _custom_role_blocks(raw: str) -> dict[str, str]:
    """{name: body} for each google_project_iam_custom_role block, with comments removed."""
    pattern = r'^resource "google_project_iam_custom_role" "([\w-]+)" \{\r?\n(.*?)^\}'
    return {m.group(1): m.group(2) for m in re.finditer(pattern, _strip_tf_comments(raw), re.M | re.S)}


def test_every_custom_iam_role_waits_for_the_apis() -> None:
    """KAN-311: on a fresh project a custom role made before the IAM API is on fails the first apply."""
    blocks: list[tuple[str, str]] = []
    declared = 0
    for tf in [*INFRA.glob("*.tf"), *(INFRA / "bootstrap").glob("*.tf")]:
        raw = tf.read_text(encoding="utf-8")
        # Counted before the strip, so a role the strip swallows makes the counts differ.
        declared += len(re.findall(r'^resource\s+"google_project_iam_custom_role"', raw, re.M))
        # A depends_on inside a comment does not count.
        for role, body in _custom_role_blocks(raw).items():
            blocks.append((f"{tf.name}: {role}", body))
    assert len(blocks) >= 2, blocks
    assert len(blocks) == declared, f"read {len(blocks)} of {declared} custom role blocks"
    for name, body in blocks:
        assert re.search(r"^\s*depends_on\s*=\s*\[\s*google_project_service\.apis\s*\]", body, re.M), (
            f"custom role {name} has no depends_on = [google_project_service.apis]"
        )


# KAN-351: google resources that need no API enabled first, each with its reason. Empty today: every google_*
# resource in infra/gcp and infra/gcp/bootstrap uses an API that google_project_service turns on.
RESOURCES_NEEDING_NO_API: dict[str, str] = {}


def _tf_resource_blocks(raw: str) -> dict[str, str]:
    """{"type.name": body} for each top-level resource block, with comments removed."""
    text = _strip_tf_comments(raw)
    pattern = r'^resource\s+"(\w+)"\s+"([\w-]+)"\s+\{\r?\n(.*?)^\}'
    return {f"{m.group(1)}.{m.group(2)}": m.group(3) for m in re.finditer(pattern, text, re.M | re.S)}


def _resources_not_waiting_for_an_api(directory_sources: list[str], allow: dict[str, str] | None = None) -> list[str]:
    """Names the google_* resources of one Terraform directory that neither reference a google_project_service
    of that directory nor reference a resource that already does (transitively)."""
    allow = RESOURCES_NEEDING_NO_API if allow is None else allow
    blocks: dict[str, str] = {}
    for raw in directory_sources:
        blocks.update(_tf_resource_blocks(raw))
    services = {name for name in blocks if name.startswith("google_project_service.")}
    refs = {name: set(re.findall(r"\b(google_\w+\.[\w-]+)", body)) - {name} for name, body in blocks.items()}
    ok = set(services) | set(allow)
    changed = True
    while changed:
        changed = False
        for name, found in refs.items():
            if name not in ok and found & ok:
                ok.add(name)
                changed = True
    return sorted(name for name in blocks if name.startswith("google_") and name not in ok)


def test_every_google_resource_waits_for_the_apis() -> None:
    """KAN-351: on a fresh project a resource made before its API is on fails the first apply. Each google_* resource
    names a google_project_service of its directory (bootstrap enables its own), directly or through a resource that does."""
    seen = 0
    for directory in (INFRA, INFRA / "bootstrap"):
        sources = [tf.read_text(encoding="utf-8") for tf in sorted(directory.glob("*.tf"))]
        names = [name for raw in sources for name in _tf_resource_blocks(raw)]
        declared = sum(len(re.findall(r'^resource\s+"google_', raw, re.M)) for raw in sources)
        assert len([n for n in names if n.startswith("google_")]) == declared, f"read fewer google blocks than declared in {directory}"
        seen += declared
        assert any(n.startswith("google_project_service.") for n in names), f"{directory} enables no API"
        for name in _resources_not_waiting_for_an_api(sources):
            pytest.fail(f"{name} has no depends_on = [google_project_service.apis] (or a reference to one, or to a resource that has)")
    assert seen >= 10, seen


def test_a_trailing_comment_naming_the_api_is_not_a_wait() -> None:
    raw = """
resource "google_project_service" "apis" {
  service = "compute.googleapis.com"
}

resource "google_compute_network" "bench" {
  name = "a#b" # depends_on = [google_project_service.apis]
  note = "x" // google_project_service.apis
}
"""
    assert "google_project_service.apis" not in _tf_resource_blocks(raw)["google_compute_network.bench"]
    assert 'name = "a#b"' in _tf_resource_blocks(raw)["google_compute_network.bench"]
    assert _resources_not_waiting_for_an_api([raw]) == ["google_compute_network.bench"]


def test_a_quoted_slash_star_keeps_the_text_after_it_and_a_block_comment_is_not_a_wait() -> None:
    raw = """
resource "google_project_service" "apis" {
  service = "compute.googleapis.com"
}

resource "google_compute_network" "bench" {
  name = "a/*b"
  /* depends_on = [google_project_service.apis]
     still a comment */
  note = "after"
}
"""
    body = _tf_resource_blocks(raw)["google_compute_network.bench"]
    assert 'name = "a/*b"' in body
    assert 'note = "after"' in body
    assert "google_project_service.apis" not in body
    assert _resources_not_waiting_for_an_api([raw]) == ["google_compute_network.bench"]


def test_a_custom_role_check_keeps_text_after_a_quoted_slash_star() -> None:
    raw = """
resource "google_project_iam_custom_role" "r" {
  title = "a/*b"
  /* depends_on = [google_project_service.apis] */
  # depends_on = [google_project_service.apis]
  role_id = "after"
}
"""
    body = _custom_role_blocks(raw)["r"]
    assert 'title = "a/*b"' in body
    assert 'role_id = "after"' in body
    assert "google_project_service.apis" not in body


def test_a_google_resource_with_no_api_wait_is_caught() -> None:
    snippet = """
resource "google_project_service" "apis" {
  service = "compute.googleapis.com"
}

resource "google_compute_network" "bench" {
  name = "n"
}

resource "google_compute_subnetwork" "bench" {
  network = google_compute_network.bench.id
}

# depends_on = [google_project_service.apis] in a comment does not count
resource "google_service_account" "ci" {
  account_id = "ci"
}

resource "google_compute_firewall" "ok" {
  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket" "free" {
  name = "b"
}
"""
    assert _resources_not_waiting_for_an_api([snippet]) == [
        "google_compute_network.bench",
        "google_compute_subnetwork.bench",
        "google_service_account.ci",
        "google_storage_bucket.free",
    ]
    assert _resources_not_waiting_for_an_api([snippet], {"google_storage_bucket.free": "needs no API"}) == [
        "google_compute_network.bench",
        "google_compute_subnetwork.bench",
        "google_service_account.ci",
    ]


# ---------- the daily record of the billed cost (KAN-545) ----------

def test_the_cost_workflow_is_daily_main_only_and_runs_only_the_recorder() -> None:
    workflow = _workflow("cloud-costs.yml")
    on = workflow[True]
    assert set(on) == {"schedule", "workflow_dispatch"} and on["workflow_dispatch"]["inputs"]["dry_run"]["type"] == "boolean"
    minute, _, *rest = on["schedule"][0]["cron"].split()
    assert rest == ["*", "*", "*"] and int(minute) % 30 != 0
    assert workflow["permissions"] == {"contents": "read", "id-token": "write"}
    (job,) = workflow["jobs"].values()
    assert job["if"] == "github.ref == 'refs/heads/main'" and "environment" not in job
    assert all(re.search(r"@[0-9a-f]{40}$", use) for use in _uses(job))
    auth = next(s for s in job["steps"] if s.get("uses") == GCP_AUTH)
    assert "vars.GCP_WORKLOAD_IDENTITY_PROVIDER != ''" in auth["if"] and "vars.GCP_COST_SERVICE_ACCOUNT != ''" in auth["if"]
    assert "pytest" not in _runs(job) and "python3 -m evals.cloud_bill" in _runs(job)
    text = (WORKFLOWS / "cloud-costs.yml").read_text(encoding="utf-8")
    assert "API_KEY" not in text and "gcloud compute" not in text
    assert "secrets.GCP_BILLING_TABLE" in text and "vars.GCP_BILLING_TABLE" not in text


def test_the_cost_reader_can_only_read_the_export_from_that_one_workflow() -> None:
    tf = (INFRA / "costs.tf").read_text(encoding="utf-8")
    assert "vickey-kapoor/Operon/.github/workflows/cloud-costs.yml@refs/heads/main" in tf
    assert sorted(re.findall(r'"(roles/[\w.]+)"', tf)) == [
        "roles/bigquery.dataViewer", "roles/bigquery.jobUser", "roles/iam.workloadIdentityUser"]
    assert 'dataset_id = "billing_export"' in tf and 'account_id   = "operon-cost-reader"' in tf
    assert '"bigquery.googleapis.com"' in (INFRA / "main.tf").read_text(encoding="utf-8")
    assert 'output "cost_reader_email"' in tf


def test_nothing_private_reaches_the_cost_workflow_as_a_variable() -> None:
    """A repository variable is printed unmasked in this public repo's logs; a secret is masked."""
    text = (WORKFLOWS / "cloud-costs.yml").read_text(encoding="utf-8")
    # Where to sign in to Google: its project is already named in this repository.
    assert set(re.findall(r"\bvars\.(\w+)", text)) == {"GCP_WORKLOAD_IDENTITY_PROVIDER", "GCP_COST_SERVICE_ACCOUNT"}
    (job,) = _workflow("cloud-costs.yml")["jobs"].values()
    env = next(s["env"] for s in job["steps"] if "evals.cloud_bill" in s.get("run", ""))
    for name in ("DATABASE_URL", "GCP_BILLING_TABLE", "GCP_BILLING_PROJECTS", "AZURE_COST_CLIENT_ID",
                 "AZURE_COST_TENANT_ID", "AZURE_COST_SUBSCRIPTION_ID"):
        assert env[name] == f"${{{{ secrets.{name} }}}}", name
