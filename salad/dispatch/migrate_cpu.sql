-- One-time change for the Prime95 (CPU) workers, on a database made before them:
--   npx wrangler d1 execute dfprp-work --remote --file migrate_cpu.sql
-- (schema.sql already has these columns for a new database.)
ALTER TABLE exps ADD COLUMN kind TEXT;
ALTER TABLE exps ADD COLUMN prev_kind TEXT;
ALTER TABLE exps ADD COLUMN ck_kind TEXT;
