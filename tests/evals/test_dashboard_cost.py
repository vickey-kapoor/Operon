"""KAN-543 (dashboard/app.js): the Cost tab's three pages, drawn in Node like test_dashboard_pages.py. All amounts
and names are made up."""

from __future__ import annotations

from tests.evals.test_dashboard_pages import _run, _show, needs_node

pytestmark = needs_node

# December is over its cap and has lines and a detail; November is under it and older, with none.
SETUP = """
const out = (v) => process.stdout.write(JSON.stringify(v));
const listeners = new Map();
Node.prototype.addEventListener = function (kind, fn) { listeners.set(this, { ...listeners.get(this), [kind]: fn }); };
const item = (group, name, usd, extra = {}) => ({ group, item: name, usd, basis: usd === null ? "unknown" : "billed",
  counted: true, note: "", ...extra });
const line = (name, usd, extra = {}) => ({ name, usd, ...extra });
const december = { month: "2026-12", updated_at: "2026-12-27T03:55:00Z", cap_usd: 50, note: "Example month note.",
  group_notes: { "Model APIs": "Example sentence about the models." }, items: [
    item("Model APIs", "Example model", 30, { title: "Example model, from Example Inc", note: "Example item note.",
      lines: [line("Example part one", 20, { note: "Example line note." }), line("Example part two", 10)],
      detail: { title: "What the Example cost was for", lines: [line("Example job", 29),
        line("Example rest", 1, { explained: false })] } }),
    item("Model APIs", "Example other model", 0),
    item("Cloud", "Example cloud", 25.01, { lines: [line("Example disk", 10), line("Example machine", 10),
      line("Example address", 5.03)] }),
    item("Cloud", "Example second cloud", 4),
    item("Other", "Example tracker", 0, { basis: "free plan" }), item("Other", "Example host", 0, { basis: "free plan" }),
  ] };
const november = { month: "2026-11", updated_at: "2026-11-30T12:00:00Z", cap_usd: 50, items: [
  item("Model APIs", "Example model", 10), item("Cloud", "Example cloud", 5)] };
state.bill = { configured: true, months: [december, november], skipped: [] };
const page = (name = null) => { const v = costView(name); for (const f of pending.splice(0)) f(); return v; };
const barOf = (v) => all(v, (n) => n.attrs && n.attrs.role === "img")[0];
const styles = (v) => all(v, (n) => n.style && n.style.cssText).map((n) => n.style.cssText);
"""


def test_over_the_cap_the_page_says_by_how_much_and_the_bar_turns_red_past_the_cap() -> None:
    text = _show("page()", SETUP)
    assert text.startswith("December 2026|")
    assert "$59.01|$9.01 over the $50 monthly cap. Use paid by credit is counted in full." in text
    found = _run(SETUP + "const b = barOf(page()); out([b.attrs['aria-label'], styles(b)]);")
    assert found[0] == "$59.01 used, against a cap of $50"
    assert any("var(--ink) 84.73%, var(--red) 84.73%" in s for s in found[1])
    assert any(s == "left:84.73%" for s in found[1])  # the mark at the cap


def test_under_and_at_the_cap() -> None:
    under = SETUP + "state.billMonth = '2026-11';"
    assert "$15.00|$35.00 under the $50 monthly cap. Use paid by credit" in _show("page()", under)
    found = _run(under + "out(styles(barOf(page())));")
    assert "width:30%" in found and not any("--red" in s for s in found)
    at = under + "november.items[0].usd = 45;"
    assert "$50.00|At the $50 monthly cap. Use paid by credit" in _show("page()", at)


def test_the_rows_name_each_group_and_only_model_apis_and_cloud_are_links() -> None:
    text = _show("page()", SETUP)
    assert "Where it went|Model APIs|Example model $30.00, Example other model $0.00|$30.00|›|" in text
    assert "Cloud|Example cloud $25.01, Example second cloud $4.00|$29.01|›|" in text
    assert "Other|Example tracker and Example host, all on free plans|$0.00|" in text
    assert "Example month note. Monthly plans such as Claude and Grok are not included." in text
    hrefs = _run(SETUP + "out(all(page(), (n) => n.tag === 'a').map((n) => n.attrs.href));")
    assert hrefs == ["#cost/models", "#cost/cloud"]
    mixed = _show("page()", SETUP + "december.items.push(item('Other', 'Example domain', 2));")
    assert "Example domain $2.00, Example tracker and Example host on free plans|$2.00|" in mixed
    none = _show("page()", SETUP + "november.items.pop(); state.billMonth = '2026-11';")
    assert "Cloud|Nothing listed|–|" in none and "Other|Nothing listed|–" in none


def test_a_group_page_total_is_the_sum_of_its_lines_and_says_what_each_item_cost() -> None:
    text = _show("page('models')", SETUP)
    assert text.startswith("‹ All costs|")
    assert "Model APIs|$30.00|Example sentence about the models.|" in text
    assert "Example model, from Example Inc|$30.00|Example item note.|" in text
    assert "Example part one|Example line note.|$20.00|Example part two|$10.00" in text
    assert "Example other model|$0.00" in text and "Not logged by model." not in text  # nothing to break down at $0
    assert "add up" not in text
    sums = _run(SETUP + """const m = december.items.filter((i) => i.group === "Model APIs");
    out([m.flatMap((i) => i.lines || []).reduce((n, l) => n + l.usd, 0), billTotals(december).groups[0].total]);""")
    assert sums == [30, 30]


def test_the_rounding_sentence_says_how_far_the_lines_are_from_the_total() -> None:
    text = _show("page('cloud')", SETUP)
    assert "Cloud|$29.01|December 2026. What each provider cost, by service." in text
    assert "The lines add up to $0.02 more than the total, because each line is rounded." in text
    less = _show("page('cloud')", SETUP + "december.items[2].lines[2].usd = 5;")
    assert "The lines add up to $0.01 less than the total, because each line is rounded." in less
    assert "Example second cloud|$4.00|Not logged by service." in text


def test_the_detail_is_a_closed_section_that_says_how_much_is_explained() -> None:
    closed = _show("page('models')", SETUP)
    assert "What the Example cost was for|$29.00 of $30.00 explained" in closed and "Example job" not in closed
    opened = _show("page('models')", SETUP + "state.open = new Set(['detail-2026-12-0']);")
    assert "Run or reason|Cost|Example job|$29.00|Example rest|$1.00|Total|$30.00" in opened


def test_a_cost_left_out_of_the_total_says_so_on_its_page() -> None:
    text = _show("page('cloud')", SETUP + "december.items[3].counted = false; december.items[3].note = 'Example.';")
    assert "Cloud|$25.01|" in text and "Example second cloud|$4.00|Example. Not in the total." in text


def test_a_cost_left_out_of_the_total_still_shows_under_other_which_has_no_page() -> None:
    mixed = SETUP + "december.items.push({ ...item('Other', 'Example shared', 40), counted: false });"
    text = _show("page()", mixed)
    assert "Example tracker and Example host on free plans, Example shared $40.00 (not in the total)|$0.00|" in text
    assert "all on free plans" not in text and "$59.01|" in text
    only = SETUP + """december.items.splice(4, 2, { ...item('Other', 'Example shared', 40), counted: false },
      { ...item('Other', 'Example lost', null), counted: false });"""
    text = _show("page()", only)
    assert "Other|Example shared $40.00 (not in the total), Example lost Not logged (not in the total)|" in text
    assert "free plan" not in text


def test_an_amount_that_is_not_logged_is_named_and_never_zero() -> None:
    some = SETUP + "december.items[3].usd = null;"
    text = _show("page()", some)
    assert "$55.01|" in text and "Not logged, so not in the total: Example second cloud." in text
    assert "Example second cloud Not logged" in text and "Unknown" not in text
    assert "Not logged, so not in the total: Example second cloud." in _show("page('cloud')", some)
    none = SETUP + "for (const i of december.items) i.usd = null;"
    text = _show("page()", none)
    assert "December 2026|December 2026|November 2026|Not logged|Use paid by credit is counted in full." in text
    assert "over the" not in text and "under the" not in text and "$0" not in text.split("$50 cap")[0]
    assert _run(none + "out(barOf(page()).attrs['aria-label']);") == "Total not logged, against a cap of $50"


def test_choosing_a_month_redraws_and_holds_on_all_three_pages() -> None:
    found = _run(SETUP + """
    const select = all(page(), (n) => n.tag === "select")[0];
    let drawn = 0; render = () => { drawn += 1; };
    listeners.get(select).change({ target: { value: "2026-11" } });
    out([drawn, select.attrs.id, select.attrs["aria-label"], text(page()), text(page("models")), text(page("cloud"))]);""")
    assert found[:3] == [1, "bill-month", "Month"]
    main, models, cloud = found[3:]
    assert "November 2026|" in main and "$15.00" in main
    assert "Model APIs|$10.00|November 2026. What each model cost." in models
    assert "Cloud|$5.00|November 2026. What each provider cost, by service." in cloud
    # A month from before lines were saved.
    assert "Example model|$10.00|Not logged by model." in models
    assert "Example cloud|$5.00|Not logged by service." in cloud
    one = SETUP + "state.bill.months = [november];"
    for name in ("null", "'models'", "'cloud'"):
        assert _run(one + f"out(all(page({name}), (n) => n.tag === 'select').length);") == 0


def test_a_group_with_nothing_listed_says_so() -> None:
    text = _show("page('cloud')", SETUP + "november.items.pop(); state.billMonth = '2026-11';")
    assert "Nothing listed for this month." in text


def test_loading_errors_and_skipped_months_show_on_every_cost_page() -> None:
    for bill, said in (("null", "Loading the monthly bill…"), ('{ error: "boom" }', "Could not load the monthly bill: boom"),
                       ("{ configured: false, months: [] }", "No bill storage is connected"),
                       ("{ configured: true, months: [] }", "No month is saved in the bill storage yet.")):
        for name in ("null", "'models'", "'cloud'"):
            assert said in _show(f"page({name})", SETUP + f"state.bill = {bill};")
    skipped = SETUP + 'state.bill.skipped = [{ month: "2026-10", reason: "cap_usd must be a number above 0" }];'
    for name in ("null", "'models'", "'cloud'"):
        assert "October 2026 is left out: cap_usd must be a number above 0." in _show(f"page({name})", skipped)


def test_the_cost_pages_have_their_addresses() -> None:
    routes = _run("""process.stdout.write(JSON.stringify([["#cost"], ["#cost/models"], ["#cost/cloud"], ["#cost/x"],
      ["", "cost"], ["#bill"]].map(([h, s]) => routeFor(h, s))));""")
    assert [(r["tab"], r["page"], r["suite"]) for r in routes] == [
        ("cost", None, None), ("cost", "models", None), ("cost", "cloud", None), ("cost", None, None),
        ("cost", None, None), ("cost", None, None)]


def test_the_footer_says_when_the_month_was_updated_on_cost_and_results_keeps_its_own() -> None:
    found = _run(SETUP + """
    const main = new Node("main"), updated = new Node("span");
    const nav = ["results", "cost"].map((tab) => Object.assign(new Node("a"), { dataset: { tab } }));
    for (const a of nav) a.removeAttribute = function (k) { delete this.attrs[k]; };
    document.querySelectorAll = () => nav;
    document.getElementById = (id) => ({ main, updated }[id] || null);
    global.window = { scrollY: 0, scrollTo() {} };
    state.generated = new Date("2026-12-27T03:55:00Z"); state.runs = []; state.tasks = [];
    const at = (route) => { state.route = route; render(); return [text(updated), nav[1].attrs["aria-current"] || ""]; };
    out([at(routeFor("#cost")), at(routeFor("#cost/cloud")), at(routeFor("#results"))]);""")
    assert found == [["Updated Dec 26, 9:55 PM Chicago.", "page"], ["Updated Dec 26, 9:55 PM Chicago.", "page"],
                     ["Results last updated Dec 26, 9:55 PM Chicago. Scores change after a paid test run.", ""]]


def test_the_cost_tab_no_longer_counts_test_runs() -> None:
    setup = SETUP + """
    const r = run("a", "20261201T000000Z", 1, 1, {}, { cost_usd: 500 });
    loadRuns({ runs: [r] });"""
    text = _show("[page(), page('models'), page('cloud')]", setup)
    assert "What test runs used" not in text and "Wasted spend" not in text and "$500" not in text
