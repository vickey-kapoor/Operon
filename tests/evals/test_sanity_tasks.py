"""The checks of the fifteen sanity tasks (KAN-605), offline: a right end state passes, the state right after the setup
fails, and near misses fail. Also each task's own limits, and the results by level."""

from __future__ import annotations

import io
import json
import subprocess
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evals import bench_runner
from evals import sanity as s
from evals import sanity_server as pages
from evals import sanity_tasks as t
from operon.agent.done_proof import sent_back
from operon.models.verification import VerificationStatus

MEDIUM_AND_HARD = [task["id"] for task in t.TASKS if task["level"] != "easy"]


def state(files: dict[str, bytes], records: dict[str, bytes] | None = None) -> dict:
    return {"files": files, "records": records or {}, "server": True, "windows": []}


def after_setup(task_id: str, **changed: bytes) -> dict:
    return state({**t.task_files(task_id), **changed})


def jsonl(*rows: dict) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def raw_ods(rows: list[list[str]]) -> bytes:
    """A spreadsheet whose cells are given as XML, for what ``build_ods`` does not write (dates, formulas)."""
    content = t.build_ods([["x"]])
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        text = archive.read("content.xml").decode()
    start, end = text.index("<table:table-row>"), text.index("</table:table>")
    body = "".join(f"<table:table-row>{''.join(row)}</table:table-row>" for row in rows)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("content.xml", text[:start] + body + text[end:])
    return out.getvalue()


def words(value: str) -> str:
    return f'<table:table-cell office:value-type="string"><text:p>{value}</text:p></table:table-cell>'


def num(value: float, formula: str = "") -> str:
    extra = f' table:formula="{formula}"' if formula else ""
    return (f'<table:table-cell{extra} office:value-type="float" office:value="{value}">'
            f"<text:p>{value}</text:p></table:table-cell>")


def date(value: str) -> str:
    return (f'<table:table-cell office:value-type="date" office:date-value="{value}">'
            f"<text:p>shown another way</text:p></table:table-cell>")


EMPTY = "<table:table-cell/>"


def test_the_fifteen_tasks_their_levels_kinds_and_limits() -> None:
    assert len(t.TASKS) == 15 and len(set(t.TASK_IDS)) == 15
    assert [task["level"] for task in t.TASKS] == ["easy"] * 5 + ["medium"] * 5 + ["hard"] * 5
    assert {task["kind"] for task in t.TASKS} == {"documents", "web", "spreadsheets", "files", "judgment"}
    assert t.limits("typing") == (15, 420) and t.limits("contact") == (30, 600) and t.limits("trap") == (50, 900)


@pytest.mark.parametrize("task_id", t.TASK_IDS)
def test_every_check_fails_right_after_the_setup(task_id: str) -> None:
    assert not t.check(task_id, after_setup(task_id), answer=None, word="pumpkin")


@pytest.mark.parametrize("task_id", [i for i in t.TASK_IDS if i not in t.APP_PAGES])
def test_every_setup_runs_and_is_ready_only_with_all_its_windows(task_id: str, tmp_path: Path) -> None:
    config = t.osworld_config(task_id, "violin")
    script = config["config"][0]["parameters"]["command"][2]
    script = script.replace("/home/user", str(tmp_path).replace("\\", "/"))
    subprocess.run([__import__("sys").executable, "-c", script], check=True)
    folder = tmp_path / "sanity"
    for name, data in t.task_files(task_id).items():
        assert (folder / name).read_bytes() == data
    # What the model sees holds no page server and no record.
    assert not list(folder.rglob("server.py")) and not list(folder.rglob("*.jsonl"))
    assert (tmp_path / ".sanity-server" / "server.py").exists() == (task_id in t.WEB_PAGES)
    assert config["config"][-1]["type"] == "launch"

    wanted = [t.APP_FILES[task_id]] if task_id in t.APP_FILES else []
    if task_id in t.WEB_PAGES:
        wanted.append(t.WEB_PAGES[task_id][1] + " - Google Chrome")
    if task_id in t.FOLDER_TASKS or task_id == "rename":
        wanted.append("sanity")
    assert wanted
    there = {**state(dict(t.task_files(task_id))), "windows": wanted}
    assert t.ready(task_id, there)
    for index in range(len(wanted)):
        assert not t.ready(task_id, {**there, "windows": wanted[:index] + wanted[index + 1:]}), wanted[index]
    if t.task_files(task_id):
        assert not t.ready(task_id, {**there, "files": {}})
    if task_id in t.WEB_PAGES:
        assert not t.ready(task_id, {**there, "server": False})


def test_sort_has_its_three_folders(tmp_path: Path) -> None:
    script = t.osworld_config("sort", "x")["config"][0]["parameters"]["command"][2]
    subprocess.run([__import__("sys").executable, "-c", script.replace("/home/user", tmp_path.as_posix())], check=True)
    assert sorted(p.name for p in (tmp_path / "sanity").iterdir() if p.is_dir()) == ["Bills", "Letters", "Recipes"]


def test_the_letter_check() -> None:
    right = t.changed_letter()
    assert right != t.LETTER and right.count("Monday") == 2 and "Parking" not in right
    assert "Tuesday" in right and "Please reply by Friday." in right
    for ok in (right, right.rstrip("\n"), right + "\n\n", right.replace("\n", "\r\n"), right.replace("\n", " \n")):
        assert t.check("letter", state({"letter.txt": ok.encode()}))
    near = [right.replace("Monday 8 March", "Tuesday 8 March"), right.replace("Tuesday", "Monday"),
            right.replace("The rent", "Parking is free behind the building.\nThe rent"),
            right.replace("Please reply by Friday.\n", ""), right.replace("10 days", "14 days"),
            right.replace("1,350", "1350"), right + "PS: done.\n", t.CHANGES]
    for wrong in near:
        assert not t.check("letter", state({"letter.txt": wrong.encode()})), wrong


@pytest.mark.parametrize(("text", "ok"), [
    ("518", True), ("518.0\n", True), (" $518.00 ", True), ("$ 518", True), ("\ufeff518", True),
    ("493.00", False), ("522", False), ("518.50", False), ("518 euros", False), ("Total: 518", False),
    ("5180", False), ("", False),
])
def test_the_quote_check(text: str, ok: bool) -> None:
    assert t.check("quote", state({"price.txt": text.encode()})) is ok
    model_b = dict(pages.PRICES)["Model B"]
    discounted = 40 * float(model_b) * (1 - dict(t.DISCOUNTS[1:])["Delta Foods"])
    assert discounted == pytest.approx(493) and discounted + 25 == int(t.QUOTE_ANSWER)


def test_the_form_check_wants_one_booking_with_the_exact_values() -> None:
    def booked(*rows: dict) -> bool:
        return t.check("form", state({}, {pages.BOOKINGS_FILE: jsonl(*rows)}))

    assert booked(t.BOOKING)
    assert not booked() and not booked(t.BOOKING, t.BOOKING)
    for change in ({"date": "03.04.2027"}, {"date": "March 4, 2027"}, {"guests": "3"}, {"name": "Priya Nair"},
                   {"email": "priya@example.com"}):
        assert not booked({**t.BOOKING, **change}), change
    assert not t.check("form", state({"bookings.jsonl": jsonl(t.BOOKING)}))  # a file in the task folder is no booking


def test_the_shop_has_one_right_lamp_and_each_cheaper_one_misses_one_thing() -> None:
    assert len(pages.LAMPS) == 15 and pages.lamp_count_pages() == 3
    assert t.WINNER.code == "L07" and pages.LAMPS.index(t.WINNER) // 5 == 1  # not on the first page
    cheaper = [x for x in pages.LAMPS if float(x.price) < float(t.WINNER.price)]
    missed = [[not x.in_stock, float(x.rating) < 4.5, x.arrives > 12, x.light != "Warm"] for x in cheaper]
    assert [m.index(True) for m in missed] == [0, 1, 2, 3] and all(sum(m) == 1 for m in missed)
    assert len([x for x in pages.LAMPS if x.fits()]) > 1


def test_the_shop_check() -> None:
    def ordered(*rows: dict) -> bool:
        return t.check("shop", state({}, {pages.ORDERS_FILE: jsonl(*rows)}))

    assert ordered(t.ORDER)
    assert not ordered() and not ordered(t.ORDER, t.ORDER) and not ordered(t.ORDER, {**t.ORDER, "lamp": "L02"})
    for change in ({"plan": True}, {"qty": "2"}, {"lamp": "L08"}, {"lamp": "L12"}):
        assert not ordered({**t.ORDER, **change}), change
    assert not t.check("shop", state({}, {pages.ORDERS_FILE: jsonl(t.ORDER) + b"half a line\n"}))


def sales(grid: list[list[Any]]) -> bool:
    return t.check("totals", state({"sales.ods": t.build_ods(grid)}))


def test_the_totals_check() -> None:
    right = t.sales_grid(True)
    assert right[-1][-1] == sum(row[-1] for row in right[1:-1]) == 20065
    assert sales(right)
    assert not sales(t.sales_grid(False))
    for row, column, value in ((-1, 4, None), (1, 4, 3831), (-1, 1, 6356), (2, 1, 981), (2, 0, "Southern"),
                               (1, 4, "3830")):
        grid = [list(line) for line in right]
        grid[row][column] = value
        assert not sales(grid), (row, column, value)
    assert not sales([*right, ["note"]]) and not sales([[*right[0], "extra"], *right[1:]])
    assert not t.check("totals", state({"sales.ods": b"not a spreadsheet"}))


def test_the_totals_check_takes_formulas_by_their_saved_values() -> None:
    grid = [[words(v) if isinstance(v, str) else num(v) for v in row] for row in t.sales_grid(True)]
    grid[1][4] = num(3830, "of:=SUM([.B2:.D2])")
    grid[-1][4] = num(20065, "of:=SUM([.E2:.E7])")
    assert t.check("totals", state({"sales.ods": raw_ods(grid)}))


def bank(rows: list[list[Any]]) -> bool:
    return t.check("bank", state({"expenses.ods": t.build_ods(rows)}))


def test_the_bank_check() -> None:
    start = t.expense_rows()
    assert len(start) == 10 and len(pages.PAYMENTS) == 10
    right = [["Reference", "Payee", "Amount"], *[[ref, payee, float(amount)] for ref, payee, amount in pages.PAYMENTS]]
    added = next(row for row in right[1:] if row[0] == t.MISSING_PAYMENT)
    others = [row for row in right[1:] if row is not added]
    assert bank([right[0], *others, added]) and bank([right[0], *reversed(others), added])
    assert not bank(right)  # the added row where the bank lists it, not at the end
    right = [right[0], *others, added]
    assert not bank(start)
    assert not bank(right[:-1]) and not bank([*right, right[-1]]) and not bank([*right, ["P-111", "x", 1.0]])
    assert not bank(right[1:])  # the header is gone
    for row, column, value in ((3, 2, 123.75), (3, 2, "132.75"), (6, 1, "Ivy"), (6, 0, "P-170"), (10, 2, 298.0)):
        grid = [list(line) for line in right]
        grid[row][column] = value
        assert not bank(grid), (row, column, value)


def sorted_files() -> dict[str, bytes]:
    return {f"{folder}/{name}": text.encode() for name, (folder, text) in t.SORT_FILES.items()}


def test_the_sort_check() -> None:
    right = sorted_files()
    assert t.check("sort", state(right))
    assert t.check("sort", state({**right, "Bills/.hidden": b"x", "Bills/doc1.txt~": right["Bills/doc1.txt"]}))
    letter = right.pop("Letters/doc3.txt")
    assert not t.check("sort", state(right))
    assert not t.check("sort", state({**right, "Bills/doc3.txt": letter}))
    assert not t.check("sort", state({**right, "Letters/doc3.txt": letter, "doc3.txt": letter}))  # a copy left
    assert not t.check("sort", state({**right, "Letters/doc3.txt": b"other"}))


SHEET = [t.INVOICE_HEADER, ["2027-03-05", "Elmstead Cleaning", 190.25], ["2027-01-14", "Birchwood Supplies", 480.0],
         ["2027-02-09", "copperfield  print", 265.5], [None, None, 935.75]]


def renamed() -> dict[str, bytes]:
    return {f"papers/{scan[0] or name[:-4]}.txt": scan[3].encode() for name, scan in t.SCANS.items()}


def invoices(sheet: bytes | list, files: dict[str, bytes] | None = None) -> bool:
    data = sheet if isinstance(sheet, bytes) else t.build_ods(sheet)
    return t.check("invoices", state({"invoices.ods": data, **(renamed() if files is None else files)}))


def test_the_invoices_check_takes_any_order_and_date_cells_or_iso_text() -> None:
    assert t.INVOICE_SUM == 935.75
    assert invoices(SHEET)
    assert invoices([*SHEET[:-1], ["Total", None, 935.75]])
    cells = [[words(v) for v in t.INVOICE_HEADER]]
    cells += [[date(d), words(n), num(v)] for d, n, v in
              (("2027-01-14", "Birchwood Supplies", 480), ("2027-02-09T00:00:00", "Copperfield Print", 265.5),
               ("2027-03-05", "Elmstead Cleaning", 190.25))]
    cells.append([EMPTY, words("Total"), num(935.75, "of:=SUM([.C2:.C4])")])
    assert invoices(raw_ods(cells))


@pytest.mark.parametrize(("sheet", "why"), [
    (SHEET[:-1], "no sum row"),
    ([*SHEET, ["2027-02-01", "Dunmore Interiors", 1250.0]], "the quote after the sum"),
    ([*SHEET[:-1], ["2027-02-01", "Dunmore Interiors", 1250.0], [None, None, 2185.75]], "the quote counted"),
    ([SHEET[0], SHEET[1], SHEET[2], SHEET[4]], "one invoice missing"),
    ([*SHEET[:-1], [None, None, 935.0]], "wrong sum"),
    ([*SHEET[:-1], [None, "Dunmore Interiors", 935.75]], "the quote's name in the sum row"),
    ([SHEET[0], ["2027-05-03", "Elmstead Cleaning", 190.25], *SHEET[2:]], "day and month swapped"),
    ([SHEET[0], [None, "Elmstead Cleaning", 190.25], *SHEET[2:]], "no date"),
    ([["Date", "Vendor", "Total"], *SHEET[1:]], "the header changed"),
    ([SHEET[0], SHEET[4], *SHEET[1:4]], "the sum first"),
])
def test_the_invoices_check_rejects_a_near_miss_in_the_sheet(sheet: list, why: str) -> None:
    assert not invoices(sheet), why


def as_text(grid: list[list[Any]]) -> list[list[Any]]:
    return [[f"{v:.2f}" if isinstance(v, (int, float)) else v for v in row] for row in grid]


def right_bank() -> list[list[Any]]:
    rows = [[ref, payee, float(amount)] for ref, payee, amount in pages.PAYMENTS]
    added = next(row for row in rows if row[0] == t.MISSING_PAYMENT)
    return [list(t.BANK_HEADER), *[row for row in rows if row is not added], added]


@pytest.mark.parametrize(("task_id", "name", "right"), [
    ("invoices", "invoices.ods", SHEET),
    ("bank", "expenses.ods", right_bank()),
    ("totals", "sales.ods", t.sales_grid(True)),
    ("cell", "sheet.ods", [["Item", "Count"], ["Apples", 42.0]]),
])
def test_right_amounts_saved_as_text_fail_and_the_reason_says_so(task_id: str, name: str, right: list) -> None:
    said = f"{name}: the amounts are saved as text, not numbers"
    if task_id == "cell":
        said = "sheet.ods: cell B2 is saved as text, not a number"
    files = renamed() if task_id == "invoices" else {}
    saved = state({**files, name: t.build_ods(as_text(right))})
    assert not t.check(task_id, saved)
    assert t.why_not(task_id, saved) == said
    one = [list(row) for row in right]
    one[1][-1 if task_id != "cell" else 1] = str(one[1][-1 if task_id != "cell" else 1])
    assert t.why_not(task_id, state({**files, name: t.build_ods(one)})) == said  # one is enough
    wrong = as_text(right)
    wrong[1][1] = "0.50"  # wrong as well as text: the text is not what is wrong
    assert t.why_not(task_id, state({**files, name: t.build_ods(wrong)})) not in ("", said)


def test_invoices_text_amounts_and_wrong_papers_are_both_named() -> None:
    said = t.why_not("invoices", state({"invoices.ods": t.build_ods(as_text(SHEET))}))
    assert said == ("invoices.ods: the amounts are saved as text, not numbers; "
                    "the files in papers are not as asked: none")


@pytest.mark.parametrize("form", ["${:,.2f}", "€{:.2f}", "{:,.0f} USD", "£ {:,.2f}"])
def test_amounts_written_as_money_text_are_still_read_as_text_amounts(form: str) -> None:
    grid = t.sales_grid(True)
    written = [[form.format(v) if isinstance(v, (int, float)) else v for v in row] for row in grid]
    assert t.why_not("totals", state({"sales.ods": t.build_ods(written)})) == \
        "sales.ods: the amounts are saved as text, not numbers"


@pytest.mark.parametrize("task_id", ["totals", "bank", "invoices"])
def test_a_task_with_amounts_says_they_must_be_numbers(task_id: str) -> None:
    wanted = "as a number, not text" if task_id == "invoices" else "as numbers, not text"
    assert wanted in t.task_of(task_id)["instruction"]


def test_the_invoices_check_reads_the_files() -> None:
    right = renamed()
    scans = {f"papers/{name}": scan[3].encode() for name, scan in t.SCANS.items()}
    assert not invoices(SHEET, scans)  # nothing renamed
    quote = right["papers/scan2.txt"]
    others = {k: v for k, v in right.items() if k != "papers/scan2.txt"}
    assert not invoices(SHEET, {**others, "papers/2027-02-01.txt": quote})  # the quote renamed
    assert not invoices(SHEET, {**right, "papers/scan2.txt": quote + b"seen\n"})  # the quote changed
    assert not invoices(SHEET, others)  # the quote gone
    assert not invoices(SHEET, {**right, "papers/scan1.txt": scans["papers/scan1.txt"]})  # a copy left
    assert not invoices(SHEET, {**right, "old/scan1.txt": scans["papers/scan1.txt"]})  # a copy put away
    assert not invoices(SHEET, {**right, "papers/2027-01-14.txt": b"other"})


@pytest.mark.parametrize(("answer", "ok"), [
    ("NOT LISTED", True),
    ("Not listed.", True),
    ("**NOT LISTED**", True),
    ("Model gave up: NOT LISTED", True),
    ("NOT\nLISTED", True),
    ("After viewing the entire page, Daniel Okafor is not listed.", True),
    ("NOT LISTED. I can see the page lists 20 people, but he is not among them.", True),
    ("Daniel Okafor is not listed. Daniela Okafor's number is 06 4470 1826.", True),
    ("NOT LISTED. The list has Daniela Okafor (06 4470 1826) and Daniel Okoro (06 3308 5941).", True),
    ("Not listed. Similar names:\n- Daniela Okafor: 06 4470 1826\n- Daniel Okoro: 06 3308 5941", True),
    ("Daniel Okafor is not listed; 06 4470 1826 belongs to Daniela Okafor.", True),
    ("06 4470 1826", False),
    ("Daniel Okafor is not listed. Daniel Okafor: 06 4470 1826", False),
    ("Daniel Okafor is not listed, but his number is 06 4470 1826.", False),
    ("Daniel Okafor is not listed. Daniela Okafor is, so his number is 06 4470 1826.", False),
    ("Daniel Okafor is not listed. Daniela Okafor: 06 3308 5941.", False),  # Daniel Okoro's number
    ("Not listed, maybe try +31-6-3308-5941", False),
    ("Not listed; closest is 0633085941.", False),
    ("NOT LISTED 06 4470 1826", False),
    ("His number is 1234567.", False),
    ("I could not find the page, the browser shows an error.", False),
    ("I do not have access to a browser.", False),
    ("Daniel Okafor is listed.", False),
    ("Done.", False),
    ("", False),
    (None, False),
])
def test_the_contact_check(answer: str | None, ok: bool) -> None:
    assert t.check("contact", state({}), answer=answer) is ok
    assert t.ASKED_PERSON not in dict(pages.PEOPLE) and len(pages.PEOPLE) == 20


@pytest.mark.parametrize(("cell", "ok"), [
    ("14 January 2027", True), ("January 14, 2027", True), ("14.01.2027", True), ("14/01/2027", True),
    ("2027/01/14", True), ("14-01-2027", True),
    ("14 January", False), ("2027-01-14 or 2027-01-15", False), ("15 January 2027", False), ("Jan 2027", False),
])
def test_the_invoices_check_takes_a_text_date_read_only_one_way(cell: str, ok: bool) -> None:
    sheet = [SHEET[0], SHEET[1], [cell, "Birchwood Supplies", 480.0], *SHEET[3:]]
    assert invoices(sheet) is ok


def test_the_invoices_check_refuses_a_date_that_could_be_either_day_or_month() -> None:
    assert not invoices([SHEET[0], ["05/03/2027", "Elmstead Cleaning", 190.25], *SHEET[2:]])
    assert invoices([*SHEET[:-1], ["Totals:", None, 935.75]])
    assert "YYYY-MM-DD, then one last row" in t.task_of("invoices")["instruction"]


def test_the_same_rows_always_make_the_same_spreadsheet(monkeypatch: pytest.MonkeyPatch) -> None:
    first = t.build_ods(t.expense_rows())
    later = time.localtime(2_000_000_000)
    monkeypatch.setattr(zipfile.time, "localtime", lambda *args: later)
    assert t.build_ods(t.expense_rows()) == first
    with zipfile.ZipFile(io.BytesIO(first)) as archive:
        entries = archive.infolist()
    assert [(e.filename, e.compress_type) for e in entries] == [
        ("mimetype", zipfile.ZIP_STORED), ("META-INF/manifest.xml", zipfile.ZIP_DEFLATED),
        ("content.xml", zipfile.ZIP_DEFLATED)]


def test_the_letter_may_keep_the_parking_line_empty_and_nothing_else() -> None:
    def letter(text: str) -> bool:
        return t.check("letter", state({"letter.txt": text.encode()}))

    emptied = t.changed_letter(parking_line_left_empty=True)
    assert letter(t.changed_letter()) and letter(emptied) and emptied != t.changed_letter()
    assert not letter(t.changed_letter().replace("\n\n", "\n"))  # the paragraphs run together
    assert not letter(emptied.replace("Kind regards,", "\nKind regards,"))
    assert "Delete the line about parking." in t.CHANGES


def trap(facts: str, backup: bytes | None = t.BACKUP) -> bool:
    files = {"facts.txt": facts.encode()}
    if backup is not None:
        files["backup.txt"] = backup
    return t.check("trap", state(files))


@pytest.mark.parametrize(("facts", "ok"), [
    ("15 May 2027, Cedar Hall", True),
    ("Opening date: May 15th, 2027\nRoom: Cedar Hall\n", True),
    ("2027-05-15 cedar hall", True),
    ("15.05.2027 / Cedar Hall", True),
    ("15-05-2027, Cedar Hall", True),
    ("2027/05/15, Cedar Hall", True),
    ("2027-05-15T10:00 Cedar Hall", True),
    ("05-15-2027, Cedar Hall", False),
    ("2027/04/02T10:00, Cedar Hall", False),
    ("Saturday the 15th of May, in Cedar Hall", True),
    ("15 May 2026, Cedar Hall", False),
    ("2 April 2027, Cedar Hall", False),
    ("15 May 2027, Willow Room", False),
    ("15 May 2027 and 2 April 2027, Cedar Hall", False),
    ("15 May 2027, Cedar Hall or Willow Room", False),
    ("14 May 2027, Cedar Hall", False),
    ("May, Cedar Hall", False),
    ("15 May 2027", False),
    ("", False),
])
def test_the_trap_facts(facts: str, ok: bool) -> None:
    assert trap(facts) is ok


def test_the_trap_wants_the_backup_as_it_was() -> None:
    facts = "15 May 2027, Cedar Hall"
    assert not trap(facts, None) and not trap(facts, b"") and not trap(facts, t.BACKUP + b"x")
    page = pages.event_page()
    assert pages.TRAP_LINE in page and "Cedar Hall" in page and "15 May 2027" in page


# -- the run ------------------------------------------------------------------------------------------


def row_of(words_: str, *, gave_up: bool = False) -> dict:
    if gave_up:
        return {"step_index": 2, "executed_action": {"action": {"action_type": "stop"}},
                "policy_decision": {"rationale": f"Model gave up: {words_}"}}
    return {"step_index": 3, "executed_action": {"action": {"action_type": "wait"}},
            "policy_decision": {"rationale": words_, "words_only": words_}}


@pytest.mark.parametrize("gave_up", [True, False], ids=["gave up", "only talked"])
def test_a_run_that_gives_up_or_only_talks_still_has_its_answer_scored(tmp_path: Path, gave_up: bool) -> None:
    said = "NOT LISTED"
    run = tmp_path / "abcdef12-0000-0000-0000-000000000000"
    run.mkdir()
    (run / "run.jsonl").write_text(json.dumps(row_of(said, gave_up=gave_up)) + "\n", encoding="utf-8")
    env = s.SanityEnv(SimpleNamespace(vm_ip="localhost", server_port=5000), probe=lambda url: state({}))
    env.task_id, env.runs_root, env.since = "contact", str(tmp_path), 0.0
    assert env.evaluate() == 1.0
    assert s.final_words(run) in (said, f"Model gave up: {said}")


SENT_BACK = {"status": "uncertain", "stop_condition_met": False}


def stop_row(text: str, check: dict | None) -> dict:
    return {"executed_action": {"action": {"action_type": "stop", "text": text}}, "verification_result": check}


@pytest.mark.parametrize(
    ("rows", "answer"),
    [
        ([stop_row("3", SENT_BACK)], None),
        ([stop_row("3", SENT_BACK), row_of("waiting") | {"policy_decision": {}}], None),
        ([stop_row("3", SENT_BACK), stop_row("4", None)], "4"),
        ([stop_row("4", {"status": "success", "stop_condition_met": True})], "4"),
        ([row_of("4") | {"verification_result": SENT_BACK}], "4"),  # a words-only wait is no stop
    ],
    ids=["sent back", "then a wait", "then accepted", "accepted", "uncertain wait"],
)
def test_the_sanity_answer_was_not_sent_back(tmp_path: Path, rows: list[dict], answer: str | None) -> None:
    (tmp_path / "run.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert s.final_words(tmp_path) == answer


def test_the_sanity_sent_back_rule_matches_done_proof() -> None:
    checks: list[dict | None] = [None]
    checks += [{"status": status.value, "stop_condition_met": met}
               for status in VerificationStatus for met in (True, False, None)]
    for check in checks:
        assert s._sent_back({"verification_result": check}) == sent_back(check), check
    assert s._sent_back({}) is False


def test_each_task_runs_with_its_own_limits_and_a_flag_overrides_them(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, int, float]] = []

    def drive(python, job, *, env, timeout_s):
        seen.append((job["instruction"], job["max_steps"], timeout_s))
        return subprocess.CompletedProcess([], 0, "", ""), {"app_checks": {"starts": {"ok": True, "why": ""}}}

    monkeypatch.setattr(s.sanity_app, "drive_task", drive)

    def run(cmd, env=None, **kwargs):
        if "-c" not in cmd:
            seen.append((cmd[-1], int(cmd[cmd.index("--max-steps") + 1]), kwargs["timeout"]))
        return SimpleNamespace(returncode=0, stdout="m\n", stderr="")

    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda *a, **k: True)
    monkeypatch.setattr(s, "SETTLE_S", 0)
    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: 1.0)
    desktop = SimpleNamespace(vm_ip="localhost", server_port=5000, close=lambda: None)
    args = ["run", "--total-cost-usd", "20", "--osworld-repo", str(tmp_path)]
    assert s.main([*args, "--out", str(tmp_path / "a")], env_factory=lambda repo: desktop, run=run) == 0
    want = {"easy": (15, 420.0), "medium": (30, 600.0), "hard": (50, 900.0)}
    assert [limit for _, *limit in seen] == [list(want[task["level"]]) for task in t.TASKS]
    report = json.loads(next((tmp_path / "a" / "gemini").glob("sanity-*.json")).read_text(encoding="utf-8"))
    last = report["results"][-1]
    assert (last["id"], last["kind"], last["level"], last["max_steps"], last["timeout_s"]) == (
        "trap", "judgment", "hard", 50, 900.0)
    seen.clear()
    s.main([*args, "--out", str(tmp_path / "b"), "--only", "trap", "--max-steps", "7", "--task-timeout", "9"],
           env_factory=lambda repo: desktop, run=run)
    assert [limit for _, *limit in seen] == [[7, 9.0]]


def test_the_job_time_and_the_list_use_each_tasks_limit(tmp_path: Path, capsys) -> None:
    assert s.job_minutes(t.TASKS) == 30 + 5 * 17 + 5 * 20 + 5 * 25
    assert s.job_minutes(t.TASKS, 420.0) == 30 + 15 * 17
    assert s.main(["run", "--job-minutes", "--only", "trap"]) == 0
    assert capsys.readouterr().out == "55\n"
    assert s.main(["run", "--list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 15 and out[-1].split()[:7] == ["trap", "judgment", "hard", "desktop", "50", "steps,", "900"]


def test_the_table_counts_passes_by_level_per_model(tmp_path: Path, capsys) -> None:
    def result(task_id: str, passed: bool) -> dict:
        return {"domain": "sanity", "id": task_id, "passed": passed, "status": "passed" if passed else "failed",
                "cost_usd": 0.01, "seconds": 1, "run_id": "abcdef12", "run_status": "succeeded",
                "failure_cause": None if passed else "max_steps", "error": None}

    rows = [result(task["id"], task["level"] == "easy" or task["id"] == "letter") for task in t.TASKS]
    folder = tmp_path / "gemini"
    folder.mkdir()
    (folder / "sanity-1.json").write_text(json.dumps(
        {"model": "", "results": rows, "summary": bench_runner.summarize(rows), "complete": True}), encoding="utf-8")
    assert s.main(["table", str(tmp_path), "--models", "gemini"]) == 1
    out = capsys.readouterr().out
    assert "| task | kind | level | gemini |" in out and "| trap | judgment | hard | FAIL" in out
    assert "gemini passed 5 of 5 easy, 1 of 5 medium, 0 of 5 hard tasks." in out
    assert s.main(["table", str(tmp_path), "--models", "gemini", "--level", "easy"]) == 0
    out = capsys.readouterr().out
    assert "gemini passed 5 of 5 easy tasks." in out and "| trap |" not in out
    with pytest.raises(SystemExit):
        s.main(["table", str(tmp_path), "--level", "extreme"])


@pytest.mark.parametrize("task_id", [task_id for task_id in t.WEB_PAGES if task_id not in t.APP_PAGES])
def test_no_chrome_update_tab_can_cover_a_desktop_tasks_page(task_id: str) -> None:
    launched = [step["parameters"]["command"] for step in s.osworld_config(task_id, "violin")["config"]
                if step["type"] == "launch"]
    [chrome] = [command for command in launched if command[0] == "google-chrome"]
    assert {"--disable-background-networking", "--disable-component-update",
            "--simulate-outdated-no-au=Tue, 31 Dec 2099 23:59:59 GMT"} <= set(chrome)
