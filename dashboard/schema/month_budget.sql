-- What evals/month_budget.py writes, to say whether a paid run fits in the month's $100 (KAN-713). The program applies
-- this file itself when a table is missing; applying it in the Neon SQL editor is the same. Safe to apply again.
-- The site reads neither table, so dashboard_ro gets no grant. This repository is public: real amounts never go in it.

-- One workflow run whose limit is set aside in a month.
CREATE TABLE IF NOT EXISTS paid_run_budget (
    run_id     bigint PRIMARY KEY,
    month      text NOT NULL CHECK (month ~ '^\d{4}-(0[1-9]|1[0-2])$'),
    limit_usd  numeric NOT NULL CHECK (limit_usd >= 0 AND limit_usd < 10000),  -- NaN fails this too
    google_vm  boolean NOT NULL DEFAULT false,
    checked_at timestamptz NOT NULL DEFAULT now(),
    real_usd   numeric CHECK (real_usd >= 0 AND real_usd < 10000)  -- typed by hand: its models' real cost, lost calls included
);

-- Every check and why it answered so. The job log shows only the answer.
CREATE TABLE IF NOT EXISTS month_budget_checks (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    checked_at timestamptz NOT NULL DEFAULT now(),
    run_id     bigint,  -- null for a try
    month      text NOT NULL,
    fits       boolean NOT NULL,
    reason     text,
    sums       jsonb
);
