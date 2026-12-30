-- The cost figures typed by hand (KAN-648). No importer writes these tables: apply this file in the Neon SQL editor
-- as the owner, and write figures there too (dashboard/README.md, "Monthly bill"). Safe to apply again.
-- This repository is public: real amounts, item names and notes never go in it.

-- One month of the bill. value.month must be the same as month.
CREATE TABLE IF NOT EXISTS typed_bill (
    month    text PRIMARY KEY,
    value    jsonb NOT NULL,
    saved_at timestamptz NOT NULL DEFAULT now()
);

-- What a paid workflow run's lost model calls cost: {usd, count, note?}.
CREATE TABLE IF NOT EXISTS lost_calls (
    run_id text PRIMARY KEY,
    entry  jsonb NOT NULL
);

-- Plans and weekly history kept off the site. The site never reads it, so dashboard_ro gets no grant.
CREATE TABLE IF NOT EXISTS cost_log (
    kind text,
    key  text,
    data jsonb NOT NULL,
    PRIMARY KEY (kind, key)
);

-- The site's read-only role, where it exists.
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') THEN
    GRANT SELECT ON typed_bill, lost_calls TO dashboard_ro;
  END IF;
END $$;
