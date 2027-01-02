// KAN-713: evals/month_budget.py works out a month's total by the Cost tab's rules. Both read the same made-up cases.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, test } from "node:test";
import { withCloud } from "../server/bill.js";

const { cases } = JSON.parse(readFileSync(new URL("./fixtures/month-total.json", import.meta.url), "utf8"));
const MONTH = "2026-12";
const realNow = Date.now;
afterEach(() => { Date.now = realNow; });

const days = (from, to) => {
  const found = [];
  for (let day = Date.parse(from); day <= Date.parse(to); day += 86_400_000) found.push(new Date(day).toISOString().slice(0, 10));
  return found;
};

for (const { name, today, items, rows, tab_usd } of cases) {
  test(`month total: ${name}`, () => {
    Date.now = () => Date.parse(today);
    const months = items ? [{ month: MONTH, updated_at: today, cap_usd: 100, items }] : [];
    const billed = rows.map(({ provider, service, usd, from, to, month = MONTH }) =>
      ({ month, provider, service, usd, first_day: from, last_day: to, days: days(from, to), fetched_at: today }));
    const month = withCloud({ months }, billed).months.find((m) => m.month === MONTH);
    // billTotals in app.js, which a test cannot import.
    const counted = month.items.filter((i) => i.counted && i.usd !== null);
    assert.equal(Math.round(counted.reduce((n, i) => n + i.usd, 0) * 100) / 100, tab_usd);
  });
}
