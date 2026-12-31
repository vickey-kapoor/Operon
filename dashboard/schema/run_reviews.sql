-- A person's review of the failed tasks of an OSWorld full-list pass (KAN-681). No importer writes this table: apply
-- this file in the Neon SQL editor as the owner, and write reviews there too (dashboard/README.md, "Run reviews").
-- Safe to apply again. This repository is public: real review notes never go in it.

-- One pass. run_ids: its workflow run ids, sorted as text and joined by commas. entry:
--   {reviewed, not_run_why?, tasks: [{task, kind, why, note, step?, sure}]}
CREATE TABLE IF NOT EXISTS run_reviews (
    run_ids text PRIMARY KEY,
    entry   jsonb NOT NULL
);

-- The site's read-only role, where it exists.
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') THEN
    GRANT SELECT ON run_reviews TO dashboard_ro;
  END IF;
END $$;
