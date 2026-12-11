PAID_RUN_PATTERNS: tuple[str, ...] = (
    # Every workflow and action (the three paid-run workflows are benchmark.yml, grounding.yml and osworld-bench.yml;
    # the merge check is pr-gate.yml, scripts/pr_gate.py and its tests).
    ".github/workflows/**",
    ".github/actions/**",
    # .claude/ and .mcp.json are not listed here: see is_claude_gated (plain agent definitions and safe skill files are
    # risky, the rest waits).
    "scripts/pr_gate.py",
    "tests/ci/test_pr_gate.py",
    # Everything under evals/ (bench, batch queue, OSWorld, grounding, live smoke, caps, suites, seasons, runners'
    # scripts), except recorded data (PAID_RUN_EXEMPT) and an edit to an EVALS_FREE module.
    "evals/**",
    # Bench-runner and VM scripts, except an edit to a SCRIPTS_FREE file.
    "scripts/**",
    # Price tables behind every cost cap, settings (caps, model defaults), model defaults.
    "src/operon/models/usage.py",
    "src/operon/core/settings.py",
    "src/operon/agent/backends/model_adapter/registry.py",
    "src/operon/agent/backends/model_adapter/models.yaml",  # price table, model ids
    "src/operon/api/runtime_config.py",  # default model, pricing check
    "src/operon/api/runtime/services.py",  # pricing check
    "src/operon/clients/**",  # model ids
    # KAN-230: cost code in the model connections (what is sent and counted on every paid call).
    "src/operon/agent/backends/model_adapter/transports/**",
    "src/operon/api/run_usage.py",  # run cost totals, split out of observer.py by KAN-319
    # KAN-279: cloud infrastructure (Terraform, VM startup script). Merging creates nothing (only a terraform apply
    # does), but this code decides what the paid machines cost and what they may reach, so Vickey sees every change.
    "infra/**",
)
EVALS_FREE: tuple[str, ...] = (
    "evals/__main__.py",
    "evals/harness.py",
    "evals/scenarios.py",
    "evals/scripted_recordings.py",
    "evals/live_hybrid_bench.py",
    "evals/live_smoke.py",
    "evals/live_view_check.py",
)
WORKFLOWS_FREE: tuple[str, ...] = (
    ".github/workflows/ci.yml",
    ".github/workflows/security.yml",
    ".github/workflows/red-test.yml",
    ".github/workflows/fork-pr-guard.yml",
    ".github/workflows/dashboard-data.yml",
)
