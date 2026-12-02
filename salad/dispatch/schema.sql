-- dfprp work server (Cloudflare D1). Apply once:  npx wrangler d1 execute dfprp-work --remote --file schema.sql
-- c is stored positive (25 for 2^n - 25); results keep dfprp's own line, where c is -25.

CREATE TABLE IF NOT EXISTS exps (
  n           INTEGER NOT NULL,
  c           INTEGER NOT NULL,
  state       TEXT    NOT NULL DEFAULT 'todo',   -- todo | leased | done | error
  lease_id    TEXT,
  lease_until INTEGER,                           -- unix seconds; a lease past this can be taken over
  worker      TEXT,                              -- who holds / last held the lease
  prev_worker TEXT,                              -- the holder before the last lease (for the takeover log)
  prev_state  TEXT,
  iter        INTEGER NOT NULL DEFAULT 0,        -- last iteration the holder reported
  ck_gen      TEXT,                              -- the current checkpoint (rows of ckpt with this gen)
  ck_parts    INTEGER,
  ck_bytes    INTEGER,                           -- gzip bytes
  ck_chars    INTEGER,                           -- base64 characters stored
  ck_sha256   TEXT,
  ck_iter     INTEGER NOT NULL DEFAULT 0,
  fails       INTEGER NOT NULL DEFAULT 0,
  leases      INTEGER NOT NULL DEFAULT 0,
  kind        TEXT,                              -- gpu | cpu: who holds / last held the lease (NULL = gpu)
  prev_kind   TEXT,
  ck_kind     TEXT,                              -- gpu (dfprp) | cpu (Prime95) checkpoint; they do not mix
  added_at    INTEGER,
  done_at     INTEGER,
  PRIMARY KEY (n, c)
);
CREATE INDEX IF NOT EXISTS exps_todo   ON exps (state, n);
CREATE INDEX IF NOT EXISTS exps_expiry ON exps (state, lease_until);

-- checkpoint files, gzip-compressed and base64-encoded by the client, in parts of at most 1,000,000 characters
-- (a D1 row holds at most 2 MB). Text, not BLOB: D1 hands a BLOB to the Worker as an array of numbers, which would
-- cost far more CPU time than the free plan's 10 ms.
CREATE TABLE IF NOT EXISTS ckpt (
  n    INTEGER NOT NULL,
  c    INTEGER NOT NULL,
  gen  TEXT    NOT NULL,
  part INTEGER NOT NULL,
  data TEXT    NOT NULL,
  PRIMARY KEY (n, c, gen, part)
);

-- every result ever received is kept, duplicates included
CREATE TABLE IF NOT EXISTS results (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  n           INTEGER NOT NULL,
  c           INTEGER NOT NULL,
  status      TEXT    NOT NULL,
  res64       TEXT    NOT NULL,
  line        TEXT    NOT NULL,                  -- the results.json.txt line, as the client sent it
  worker      TEXT,
  lease_id    TEXT,
  received_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS results_n ON results (n, c);

CREATE TABLE IF NOT EXISTS events (
  id     INTEGER PRIMARY KEY AUTOINCREMENT,
  t      INTEGER NOT NULL,
  kind   TEXT    NOT NULL,
  n      INTEGER,
  worker TEXT,
  detail TEXT
);

CREATE TABLE IF NOT EXISTS settings (
  k TEXT PRIMARY KEY,
  v TEXT
);
