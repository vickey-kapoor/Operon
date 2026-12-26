"""The Cost tab's monthly bill arithmetic (dashboard/app.js), run in Node, and its wording (KAN-514).

All amounts and names are made up."""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from tests.evals.test_dashboard_month_spend import APP_JS, _function_source

FUNCTIONS = ("chicagoParts", "monthKey", "monthStart", "fmtBill", "fmtCap", "billMonthName", "billTotals", "billAmount", "billGroupValue", "billSentence")

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _run(expression: str):
    source = APP_JS.read_text(encoding="utf-8")
    groups = re.search(r"^const BILL_GROUPS = .*$", source, re.M)
    assert groups
    clock = re.search(r"^const chicagoFmt = .*$", source, re.M)
    assert clock
    script = "\n".join([clock.group(0), groups.group(0), *(_function_source(source, name) for name in FUNCTIONS)])
    script += "\nconst c = (group, item, usd, counted = true) => ({ group, item, usd, counted });\n"
    script += f"process.stdout.write(JSON.stringify({expression}));"
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


@needs_node
def test_totals_round_to_cents_name_unknown_costs_and_leave_out_uncounted_ones() -> None:
    totals = _run("""billTotals({ items: [
        c("Model APIs", "Example model", 0.1), c("Model APIs", "Example other model", 0.2),
        c("Model APIs", "Example free model", null),
        c("Cloud", "Example cloud", null), c("Cloud", "Example spare", 5, false),
        c("Other", "Example refund", -1.2), c("Other", "Example shared", 40, false),
    ] })""")
    assert totals["total"] == -0.9
    assert totals["unknown"] == ["Example free model", "Example cloud"]
    apis, cloud, other = totals["groups"]
    assert apis == {"name": "Model APIs", "listed": 3, "unknown": ["Example free model"], "total": 0.3}
    assert cloud["total"] is None and cloud["unknown"] == ["Example cloud"]
    assert other["total"] == -1.2 and other["unknown"] == []


@needs_node
def test_a_group_reads_unknown_or_empty_rather_than_zero() -> None:
    values = _run("""billTotals({ items: [c("Model APIs", "Example model", null), c("Cloud", "Example cloud", 0)] })
        .groups.map(billGroupValue)""")
    assert values == ["Not logged", "$0.00", "–"]


@needs_node
def test_a_month_with_nothing_to_add_up_is_unknown_never_zero() -> None:
    totals = _run("""[
        [c("Model APIs", "Example model", null), c("Cloud", "Example spare", 5, false)],
        [c("Model APIs", "Example model", null), c("Cloud", "Example cloud", 0)],
        [c("Cloud", "Example spare", 5, false)],
    ].map((items) => billTotals({ items }).total)""")
    assert totals == [None, 0, 0]
    sentence = _run("""billSentence({ month: "2026-12", cap_usd: 50, items: [c("Cloud", "Example cloud", null)] },
        new Date("2026-12-08T00:00:00Z"))""")
    assert sentence == "for December 2026, against the $50 a month cap"


@needs_node
def test_bill_money_always_has_two_decimals() -> None:
    assert _run("[0, -1.2, 12.345678, 0.004, -0.001, 1234.5].map(fmtBill)") == [
        "$0.00", "-$1.20", "$12.35", "$0.00", "$0.00", "$1234.50",
    ]


@needs_node
def test_only_the_current_month_is_still_being_counted() -> None:
    sentences = _run("""["2026-12", "2026-11"].map((month) =>
        billSentence({ month, cap_usd: month === "2026-12" ? 50 : 49.5, items: [] }, new Date("2026-12-08T00:00:00Z")))""")
    assert sentences == [
        "known so far for December 2026, against the $50 a month cap",
        "for November 2026, against the $49.50 a month cap",
    ]


def test_the_bill_is_part_of_the_cost_tab_and_says_how_it_differs_from_test_runs() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    cost = _function_source(source, "costView")
    assert cost.index("billPart()") < cost.index("usagePart()")
    assert ("The bill is what Operon is charged; test runs used is our own count. "
            "Monthly plans such as Claude or Grok are not included.") in cost
    html = (APP_JS.parent / "index.html").read_text(encoding="utf-8")
    assert 'data-tab="bill"' not in html
