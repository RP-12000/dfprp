// dfprp work server: hands out exponents to GPU workers (dfprp) and CPU workers (Prime95) on rented machines, keeps each
// test's latest checkpoint so another machine can carry on when one is preempted, and stores every result.
// Cloudflare Worker + D1 (free plan is enough). Setup: see salad/README.md.
//
// Bindings / secrets:
//   DB            D1 database (schema.sql)
//   WORKER_TOKEN  secret the GPU containers send:  Authorization: Bearer <WORKER_TOKEN>
//   ADMIN_TOKEN   secret for /admin/* (adding exponents, status, results)
//
// Worker API (JSON unless noted):
//   POST /api/lease      {worker, kind}  (kind: gpu = dfprp, the default; cpu = Prime95)
//                        -> {n, c, kind, lease, lease_seconds, heartbeat_seconds, args, ckpt} | {wait, reason}
//   POST /api/heartbeat  {n, c, lease, iter}                     -> {ok} | {ok:false, lost:true}
//   PUT  /api/ckpt?n&c&lease&gen&part      (text body: one part of the base64 of the gzip of dfprp's checkpoint file,
//                                           at most 1,000,000 characters)
//   POST /api/ckpt/commit {n, c, lease, gen, parts, chars, bytes, sha256, iter}  (bytes, sha256: of the gzip data)
//   GET  /api/ckpt?n&c&lease&part          (text: that part of the current checkpoint)
//   POST /api/result     {n, c, lease, worker, result}           (result = the results.json.txt line as an object)
//   POST /api/fail       {n, c, lease, worker, reason, bad_ckpt}
//   POST /api/release    {n, c, lease}
//   POST /api/report     {worker, kind, n?, detail}              (self-test, benchmark, preemption notes)
//   GET  /api/ping
// Admin API (Authorization: Bearer <ADMIN_TOKEN>):
//   POST /admin/add?c=25       (text body: exponents separated by spaces, commas or lines)
//   POST /admin/remove?c=25    (text body: exponents; only ones not started are removed)
//   POST /admin/requeue        {n, c, keep_ckpt}                  (an n in state error, or a stuck lease)
//   POST /admin/settings       {paused, dfprp_args, lease_seconds, idle_seconds, cpu_lease_seconds, gpu_takes_cpu}
//   GET  /admin/status
//   GET  /admin/exp?n=&c=25            (one exponent: its state, lease, checkpoint and results)
//   GET  /admin/results?since=ID        (text: results.json.txt lines; header X-Last-Id)
//   GET  /admin/events?since=ID&limit=200

export const LIMITS = {
  partChars: 1000000,      // base64 characters per part; a D1 row holds at most 2 MB
  maxParts: 64,            // 48 MB of gzip data per checkpoint (2048K FFT is ~25 MB before gzip)
  jsonBytes: 65536,
  lineBytes: 16384,
  maxFails: 3,             // failed attempts before an exponent goes to state "error"
  leaseSeconds: 600,       // a lease lasts this long after the last heartbeat
  heartbeatSeconds: 60,
  cpuLeaseSeconds: 1800,   // Prime95 tests take hours; fewer heartbeats keep the free plan's daily D1 writes low
  cpuHeartbeatSeconds: 300,
  waitNoWork: 600,
  waitPaused: 300,
  addMax: 100000,
};

// dfprp options the server may hand to the workers (settings.dfprp_args); the client checks them again
const ARG_RE = /^(-B (?:[1-9]\d{1,3})|--fp32|--fp64|--fused|-report [1-9]\d{2,7})$/;

const json = (obj, status = 200, headers = {}) =>
  new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json', ...headers } });
const fail = (status, error) => json({ ok: false, error }, status);
const now = () => Math.floor(Date.now() / 1000);

export default {
  async fetch(request, env) {
    try {
      return await route(request, env);
    } catch (e) {
      if (e instanceof HttpError) return fail(e.status, e.message);
      console.error(e && e.stack || e);
      return fail(500, 'server error');
    }
  },
};

class HttpError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function route(request, env) {
  const url = new URL(request.url);
  const p = url.pathname.replace(/\/+$/, '') || '/';
  if (p === '/api/ping') return json({ ok: true, service: 'dfprp work server', ready: Boolean(env.DB && env.WORKER_TOKEN) });
  if (!env.DB) throw new HttpError(503, 'no D1 binding (DB)');
  if (p.startsWith('/api/')) {
    await auth(request, env.WORKER_TOKEN);
    const m = request.method;
    if (m === 'POST' && p === '/api/lease') return lease(env, await body(request));
    if (m === 'POST' && p === '/api/heartbeat') return heartbeat(env, await body(request));
    if (m === 'PUT' && p === '/api/ckpt') return putPart(env, url, request);
    if (m === 'POST' && p === '/api/ckpt/commit') return commit(env, await body(request));
    if (m === 'GET' && p === '/api/ckpt') return getPart(env, url);
    if (m === 'POST' && p === '/api/result') return result(env, await body(request));
    if (m === 'POST' && p === '/api/fail') return failed(env, await body(request));
    if (m === 'POST' && p === '/api/release') return release(env, await body(request));
    if (m === 'POST' && p === '/api/report') return report(env, await body(request));
    throw new HttpError(404, 'no such endpoint');
  }
  if (p.startsWith('/admin/')) {
    await auth(request, env.ADMIN_TOKEN);
    const m = request.method;
    if (m === 'POST' && p === '/admin/add') return addExps(env, url, await text(request));
    if (m === 'POST' && p === '/admin/remove') return removeExps(env, url, await text(request));
    if (m === 'POST' && p === '/admin/requeue') return requeue(env, await body(request));
    if (m === 'POST' && p === '/admin/settings') return setSettings(env, await body(request));
    if (m === 'GET' && p === '/admin/status') return status(env);
    if (m === 'GET' && p === '/admin/exp') return oneExp(env, url);
    if (m === 'GET' && p === '/admin/results') return results(env, url);
    if (m === 'GET' && p === '/admin/events') return events(env, url);
    throw new HttpError(404, 'no such endpoint');
  }
  throw new HttpError(404, 'not found');
}

// ---------- helpers

async function auth(request, secret) {
  if (!secret) throw new HttpError(503, 'token not configured');
  const got = request.headers.get('authorization') || '';
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest('SHA-256', enc.encode(got)),
    crypto.subtle.digest('SHA-256', enc.encode('Bearer ' + secret)),
  ]);
  const x = new Uint8Array(a), y = new Uint8Array(b);
  let d = 0;
  for (let i = 0; i < x.length; i++) d |= x[i] ^ y[i];
  if (d !== 0) throw new HttpError(401, 'bad token');
}

async function text(request, max = 4 * 1024 * 1024) {
  const len = Number(request.headers.get('content-length') || 0);
  if (len > max) throw new HttpError(413, 'body too large');
  const t = await request.text();
  if (t.length > max) throw new HttpError(413, 'body too large');
  return t;
}

async function body(request) {
  const t = await text(request, LIMITS.jsonBytes);
  try {
    const o = JSON.parse(t || '{}');
    if (!o || typeof o !== 'object' || Array.isArray(o)) throw new Error();
    return o;
  } catch {
    throw new HttpError(400, 'body must be a JSON object');
  }
}

function int(v, name, lo, hi) {
  const x = typeof v === 'string' && /^-?\d+$/.test(v) ? Number(v) : v;
  if (!Number.isSafeInteger(x) || x < lo || x > hi) throw new HttpError(400, `bad ${name}`);
  return x;
}
const N = (v) => int(v, 'n', 1000, 100000000);
const C = (v) => int(v ?? 25, 'c', 1, 1000000);
function str(v, name, max, re) {
  if (typeof v !== 'string' || v.length === 0 || v.length > max || (re && !re.test(v))) throw new HttpError(400, `bad ${name}`);
  return v;
}
const LEASE = (v) => str(v, 'lease', 64, /^[0-9a-f-]{36}$/);
const GEN = (v) => str(v, 'gen', 64, /^[0-9a-f]{8,64}$/);
// who is working: free text from the client (name, GPU, machine), printable only
const WHO = (v) => (typeof v === 'string' ? v : '').replace(/[^\x20-\x7e]/g, '?').slice(0, 200) || 'unknown';

async function getSettings(env) {
  const r = await env.DB.prepare('SELECT k, v FROM settings').all();
  const s = {};
  for (const row of r.results) s[row.k] = row.v;
  return s;
}

function logEvent(env, kind, n, worker, detail) {
  return env.DB.prepare('INSERT INTO events (t, kind, n, worker, detail) VALUES (?1, ?2, ?3, ?4, ?5)')
    .bind(now(), kind, n ?? null, worker ?? null, detail == null ? null : String(detail).slice(0, 4000));
}

function parseExps(t) {
  const out = [];
  for (const tok of t.split(/[\s,;\[\]]+/)) {
    if (!tok) continue;
    if (!/^\d+$/.test(tok)) throw new HttpError(400, `not an exponent: ${tok.slice(0, 30)}`);
    out.push(N(Number(tok)));
  }
  if (out.length > LIMITS.addMax) throw new HttpError(413, `at most ${LIMITS.addMax} exponents per call`);
  return [...new Set(out)];
}

// ---------- worker API

// a CPU worker (Prime95) and a GPU worker (dfprp) cannot use each other's checkpoints. CPU workers take the largest
// n, GPU workers the smallest; when nothing else is left, a GPU takes over the CPU test that is least far along
// (it is ~50x faster) and the CPU worker drops it at its next heartbeat.
const KIND = (v) => (v === 'cpu' ? 'cpu' : 'gpu');

function leaseTimes(s, kind) {
  const leaseSeconds = kind === 'cpu'
    ? Number(s.cpu_lease_seconds) || LIMITS.cpuLeaseSeconds
    : Number(s.lease_seconds) || LIMITS.leaseSeconds;
  const hb = kind === 'cpu' ? LIMITS.cpuHeartbeatSeconds : LIMITS.heartbeatSeconds;
  return { leaseSeconds, heartbeatSeconds: Math.min(hb, Math.max(3, Math.floor(leaseSeconds / 4))) };
}

async function lease(env, b) {
  const worker = WHO(b.worker);
  const kind = KIND(b.kind);
  const s = await getSettings(env);
  if (s.paused === '1') return json({ ok: true, wait: LIMITS.waitPaused, reason: 'paused' });
  const { leaseSeconds, heartbeatSeconds } = leaseTimes(s, kind);
  const steal = kind === 'gpu' && s.gpu_takes_cpu !== '0' ? 1 : 0;
  const t = now();
  const id = crypto.randomUUID();
  // one statement, so atomic. SET expressions see the row as it was, so "kind" there is the previous holder's.
  // A GPU that takes a test a CPU worked on starts it afresh: the CPU checkpoint is dropped.
  const fresh = `(?5 = 'gpu' AND (kind = 'cpu' OR ck_kind = 'cpu'))`;
  const row = await env.DB.prepare(
    `UPDATE exps SET prev_state = state, prev_worker = worker, prev_kind = COALESCE(kind, 'gpu'),
       state = 'leased', lease_id = ?1, lease_until = ?2, worker = ?3, kind = ?5, leases = leases + 1,
       ck_gen = CASE WHEN ${fresh} THEN NULL ELSE ck_gen END,
       ck_parts = CASE WHEN ${fresh} THEN NULL ELSE ck_parts END,
       ck_bytes = CASE WHEN ${fresh} THEN NULL ELSE ck_bytes END,
       ck_chars = CASE WHEN ${fresh} THEN NULL ELSE ck_chars END,
       ck_sha256 = CASE WHEN ${fresh} THEN NULL ELSE ck_sha256 END,
       ck_iter = CASE WHEN ${fresh} THEN 0 ELSE ck_iter END,
       iter = CASE WHEN ${fresh} THEN 0 ELSE iter END,
       ck_kind = CASE WHEN ${fresh} THEN NULL ELSE ck_kind END
     WHERE rowid = CASE WHEN ?5 = 'cpu' THEN COALESCE(
       -- CPU: a CPU lease that ran out (it has a Prime95 checkpoint), a test a CPU worker gave back, the largest new n
       (SELECT rowid FROM exps WHERE state = 'leased' AND kind = 'cpu' AND lease_until < ?4 ORDER BY lease_until LIMIT 1),
       (SELECT rowid FROM exps WHERE state = 'todo' AND ck_kind = 'cpu' ORDER BY n DESC LIMIT 1),
       (SELECT rowid FROM exps WHERE state = 'todo' AND ck_gen IS NULL ORDER BY n DESC LIMIT 1))
     ELSE COALESCE(
       -- GPU: a GPU lease that ran out (usually with a checkpoint), the smallest n not started on a CPU, then
       -- tests CPU workers left (lease ran out or given back), then a running CPU test, least far along first
       (SELECT rowid FROM exps WHERE state = 'leased' AND COALESCE(kind, 'gpu') = 'gpu' AND lease_until < ?4
          ORDER BY lease_until LIMIT 1),
       (SELECT rowid FROM exps WHERE state = 'todo' AND COALESCE(ck_kind, 'gpu') = 'gpu' ORDER BY n LIMIT 1),
       (SELECT rowid FROM exps WHERE state = 'leased' AND kind = 'cpu' AND lease_until < ?4 ORDER BY lease_until LIMIT 1),
       (SELECT rowid FROM exps WHERE state = 'todo' ORDER BY n LIMIT 1),
       (SELECT rowid FROM exps WHERE ?6 = 1 AND state = 'leased' AND kind = 'cpu' AND iter < 0.95 * n
          ORDER BY CAST(iter AS REAL) / n LIMIT 1))
     END
     RETURNING n, c, prev_state, prev_worker, prev_kind, ck_gen, ck_parts, ck_bytes, ck_chars, ck_sha256, ck_iter, ck_kind`)
    .bind(id, t + leaseSeconds, worker, t, kind, steal).first();
  if (!row) {
    // nothing free; when a lease is running, ask again just after it would run out (its machine may be gone)
    const next = await env.DB.prepare(
      `SELECT MIN(lease_until) AS t FROM exps WHERE state = 'leased' AND (?1 = 'gpu' OR kind = 'cpu')`).bind(kind).first();
    const idle = Number(s.idle_seconds) || LIMITS.waitNoWork;
    const wait = next && next.t ? Math.max(5, Math.min(idle, next.t - t + 2)) : idle;
    return json({ ok: true, wait, reason: 'no work' });
  }
  const stmts = [
    // parts of uploads that never got committed (their machine went away mid-upload), or a dropped CPU checkpoint
    env.DB.prepare('DELETE FROM ckpt WHERE n = ?1 AND c = ?2 AND gen IS NOT ?3').bind(row.n, row.c, row.ck_gen),
  ];
  if (row.prev_state === 'leased') {
    const what = row.prev_kind === 'cpu' && kind === 'gpu'
      ? `GPU took over the CPU test of ${row.prev_worker} (starts afresh)`
      : `lease of ${row.prev_worker} ran out; checkpoint at iteration ${row.ck_iter}`;
    stmts.push(logEvent(env, 'takeover', row.n, worker, what));
  }
  await env.DB.batch(stmts);
  const args = kind === 'cpu' ? [] : (s.dfprp_args || '').split(',').map((a) => a.trim()).filter((a) => ARG_RE.test(a));
  return json({
    ok: true, n: row.n, c: row.c, kind, lease: id, lease_seconds: leaseSeconds, heartbeat_seconds: heartbeatSeconds,
    args,
    ckpt: row.ck_gen ? { gen: row.ck_gen, parts: row.ck_parts, bytes: row.ck_bytes, chars: row.ck_chars, sha256: row.ck_sha256, iter: row.ck_iter, kind: row.ck_kind || 'gpu' } : null,
  });
}

async function heartbeat(env, b) {
  const n = N(b.n), c = C(b.c), id = LEASE(b.lease);
  const iter = b.iter == null ? 0 : int(b.iter, 'iter', 0, 1e9);
  const s = await getSettings(env);
  const gpu = leaseTimes(s, 'gpu').leaseSeconds, cpu = leaseTimes(s, 'cpu').leaseSeconds;
  const r = await env.DB.prepare(
    `UPDATE exps SET lease_until = ?1 + CASE WHEN kind = 'cpu' THEN ?7 ELSE ?6 END, iter = MAX(iter, ?2)
     WHERE n = ?3 AND c = ?4 AND lease_id = ?5 AND state = 'leased'`)
    .bind(now(), iter, n, c, id, gpu, cpu).run();
  if (r.meta.changes !== 1) return json({ ok: false, lost: true });
  return json({ ok: true, paused: s.paused === '1' });
}

async function holds(env, n, c, id) {
  const r = await env.DB.prepare(`SELECT 1 AS x FROM exps WHERE n = ?1 AND c = ?2 AND lease_id = ?3 AND state = 'leased'`)
    .bind(n, c, id).first();
  return Boolean(r);
}

async function putPart(env, url, request) {
  const q = url.searchParams;
  const n = N(q.get('n')), c = C(q.get('c')), id = LEASE(q.get('lease')), gen = GEN(q.get('gen'));
  const part = int(q.get('part'), 'part', 0, LIMITS.maxParts - 1);
  const len = Number(request.headers.get('content-length') || 0);
  if (len > LIMITS.partChars) throw new HttpError(413, 'part too large');
  if (!(await holds(env, n, c, id))) return json({ ok: false, lost: true }, 409);
  const data = await request.text();
  if (data.length === 0 || data.length > LIMITS.partChars) throw new HttpError(413, 'part empty or too large');
  await env.DB.prepare('INSERT OR REPLACE INTO ckpt (n, c, gen, part, data) VALUES (?1, ?2, ?3, ?4, ?5)')
    .bind(n, c, gen, part, data).run();
  return json({ ok: true, chars: data.length });
}

async function commit(env, b) {
  const n = N(b.n), c = C(b.c), id = LEASE(b.lease), gen = GEN(b.gen);
  const parts = int(b.parts, 'parts', 1, LIMITS.maxParts);
  const chars = int(b.chars, 'chars', 4, LIMITS.maxParts * LIMITS.partChars);
  const bytes = int(b.bytes, 'bytes', 1, chars);
  const sha = str(b.sha256, 'sha256', 64, /^[0-9a-f]{64}$/);
  const iter = int(b.iter, 'iter', 1, 1e9);
  const have = await env.DB.prepare(
    'SELECT COUNT(*) AS k, COALESCE(SUM(length(data)), 0) AS b, MIN(part) AS lo, MAX(part) AS hi FROM ckpt WHERE n = ?1 AND c = ?2 AND gen = ?3')
    .bind(n, c, gen).first();
  if (have.k !== parts || have.b !== chars || have.lo !== 0 || have.hi !== parts - 1) {
    return json({ ok: false, error: `checkpoint incomplete: ${have.k}/${parts} parts, ${have.b}/${chars} characters` }, 409);
  }
  // in one transaction: drop the previous checkpoint and point at this one, only for the lease holder and only if
  // it is further along than the one stored
  const [del, upd] = await env.DB.batch([
    env.DB.prepare(
      `DELETE FROM ckpt WHERE n = ?1 AND c = ?2 AND gen != ?3 AND gen = (SELECT ck_gen FROM exps
         WHERE n = ?1 AND c = ?2 AND lease_id = ?4 AND state = 'leased' AND ck_iter < ?5)`)
      .bind(n, c, gen, id, iter),
    env.DB.prepare(
      `UPDATE exps SET ck_gen = ?3, ck_parts = ?6, ck_bytes = ?7, ck_sha256 = ?8, ck_chars = ?9, ck_iter = ?5,
         iter = MAX(iter, ?5), ck_kind = COALESCE(kind, 'gpu')
       WHERE n = ?1 AND c = ?2 AND lease_id = ?4 AND state = 'leased' AND ck_iter < ?5`)
      .bind(n, c, gen, id, iter, parts, bytes, sha, chars),
  ]);
  if (upd.meta.changes !== 1) {
    await env.DB.prepare('DELETE FROM ckpt WHERE n = ?1 AND c = ?2 AND gen = ?3 AND gen IS NOT (SELECT ck_gen FROM exps WHERE n = ?1 AND c = ?2)')
      .bind(n, c, gen).run();
    const lost = !(await holds(env, n, c, id));
    return json({ ok: false, lost, error: lost ? 'lease lost' : 'a later checkpoint is already stored' }, 409);
  }
  return json({ ok: true });
}

async function getPart(env, url) {
  const q = url.searchParams;
  const n = N(q.get('n')), c = C(q.get('c')), id = LEASE(q.get('lease'));
  const part = int(q.get('part'), 'part', 0, LIMITS.maxParts - 1);
  const row = await env.DB.prepare(
    `SELECT k.data AS data, e.ck_gen AS gen FROM exps e JOIN ckpt k ON k.n = e.n AND k.c = e.c AND k.gen = e.ck_gen
     WHERE e.n = ?1 AND e.c = ?2 AND e.lease_id = ?3 AND e.state = 'leased' AND k.part = ?4`)
    .bind(n, c, id, part).first();
  if (!row) return fail(404, 'no such checkpoint part (or lease lost)');
  return new Response(row.data, { headers: { 'content-type': 'text/plain', 'x-gen': row.gen } });
}

function checkResult(r, n, c) {
  if (!r || typeof r !== 'object' || Array.isArray(r)) throw new HttpError(400, 'result must be an object');
  if (r.n !== n) throw new HttpError(400, 'result.n differs from n');
  if (r.c !== -c || r.k !== 1 || r.b !== 2) throw new HttpError(400, 'result is not for 2^n - c');
  if (r.status !== 'P' && r.status !== 'C') throw new HttpError(400, 'result.status must be P or C');
  str(r.res64, 'res64', 16, /^[0-9A-F]{16}$/);
  if (r.res2048 != null) str(r.res2048, 'res2048', 512, /^[0-9A-F]{512}$/);
  str(r.program, 'program', 32, /^[\w.+-]+$/);
  if (r.worktype !== 'PRP-3' || r['residue-type'] !== 1) throw new HttpError(400, 'result must be PRP-3, residue-type 1');
  const line = JSON.stringify(r);
  if (line.length > LIMITS.lineBytes) throw new HttpError(413, 'result too large');
  return line;
}

async function result(env, b) {
  const n = N(b.n), c = C(b.c);
  const id = b.lease == null ? null : LEASE(b.lease);
  const worker = WHO(b.worker);
  const r = b.result;
  const line = checkResult(r, n, c);
  const e = await env.DB.prepare('SELECT state FROM exps WHERE n = ?1 AND c = ?2').bind(n, c).first();
  if (!e) throw new HttpError(404, 'this exponent is not on the server');
  const earlier = await env.DB.prepare('SELECT res64 FROM results WHERE n = ?1 AND c = ?2').bind(n, c).all();
  const t = now();
  const stmts = [
    env.DB.prepare('INSERT INTO results (n, c, status, res64, line, worker, lease_id, received_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)')
      .bind(n, c, r.status, r.res64, line, worker, id, t),
    env.DB.prepare(`UPDATE exps SET state = 'done', done_at = ?3, lease_id = NULL, lease_until = NULL,
                    ck_gen = NULL, ck_parts = NULL, ck_bytes = NULL, ck_chars = NULL, ck_sha256 = NULL,
                    ck_kind = NULL WHERE n = ?1 AND c = ?2 AND state != 'done'`).bind(n, c, t),
    env.DB.prepare('DELETE FROM ckpt WHERE n = ?1 AND c = ?2').bind(n, c),
  ];
  if (r.status === 'P') stmts.push(logEvent(env, 'PRP', n, worker, `2^${n}-${c} is a probable prime! RES64 ${r.res64}`));
  const differ = earlier.results.filter((x) => x.res64 !== r.res64);
  if (earlier.results.length) {
    stmts.push(logEvent(env, differ.length ? 'MISMATCH' : 'duplicate', n, worker,
      differ.length ? `RES64 ${r.res64} differs from earlier ${differ.map((x) => x.res64).join(', ')}` : `same RES64 ${r.res64}`));
  }
  await env.DB.batch(stmts);
  return json({ ok: true, duplicate: earlier.results.length > 0, mismatch: differ.length > 0 });
}

async function failed(env, b) {
  const n = N(b.n), c = C(b.c), id = LEASE(b.lease), worker = WHO(b.worker);
  const reason = typeof b.reason === 'string' ? b.reason.slice(0, 3000) : '';
  const drop = b.bad_ckpt === true;
  const r = await env.DB.prepare(
    `UPDATE exps SET fails = fails + 1,
       state = CASE WHEN fails + 1 >= ?4 THEN 'error' ELSE 'todo' END,
       lease_id = NULL, lease_until = NULL,
       ck_gen = CASE WHEN ?5 THEN NULL ELSE ck_gen END,
       ck_iter = CASE WHEN ?5 THEN 0 ELSE ck_iter END,
       ck_kind = CASE WHEN ?5 THEN NULL ELSE ck_kind END
     WHERE n = ?1 AND c = ?2 AND lease_id = ?3 AND state = 'leased' RETURNING state, fails`)
    .bind(n, c, id, LIMITS.maxFails, drop ? 1 : 0).first();
  await logEvent(env, 'fail', n, worker, `${drop ? '[checkpoint dropped] ' : ''}${reason}`).run();
  if (!r) return json({ ok: false, lost: true });
  return json({ ok: true, state: r.state, fails: r.fails });
}

async function release(env, b) {
  const n = N(b.n), c = C(b.c), id = LEASE(b.lease);
  const r = await env.DB.prepare(
    `UPDATE exps SET state = 'todo', lease_id = NULL, lease_until = NULL WHERE n = ?1 AND c = ?2 AND lease_id = ?3 AND state = 'leased'`)
    .bind(n, c, id).run();
  return json({ ok: r.meta.changes === 1 });
}

const REPORT_KINDS = new Set(['start', 'selftest_ok', 'selftest_failed', 'bench', 'preempted', 'bad_node', 'note']);
async function report(env, b) {
  const kind = str(b.kind, 'kind', 32);
  if (!REPORT_KINDS.has(kind)) throw new HttpError(400, 'unknown kind');
  const n = b.n == null ? null : N(b.n);
  await logEvent(env, kind, n, WHO(b.worker), typeof b.detail === 'string' ? b.detail : JSON.stringify(b.detail ?? null)).run();
  return json({ ok: true });
}

// ---------- admin API

async function addExps(env, url, t) {
  const c = C(url.searchParams.get('c'));
  const list = parseExps(t);
  let added = 0;
  const stamp = now();
  for (let i = 0; i < list.length; i += 5000) {
    const r = await env.DB.prepare(
      `INSERT OR IGNORE INTO exps (n, c, added_at) SELECT value, ?2, ?3 FROM json_each(?1)`)
      .bind(JSON.stringify(list.slice(i, i + 5000)), c, stamp).run();
    added += r.meta.changes;
  }
  await logEvent(env, 'admin_add', null, 'admin', `${added} of ${list.length} added (c=${c})`).run();
  return json({ ok: true, added, already: list.length - added });
}

async function removeExps(env, url, t) {
  const c = C(url.searchParams.get('c'));
  const list = parseExps(t);
  let removed = 0;
  for (let i = 0; i < list.length; i += 5000) {
    const r = await env.DB.prepare(
      `DELETE FROM exps WHERE c = ?2 AND state = 'todo' AND ck_gen IS NULL AND n IN (SELECT value FROM json_each(?1))`)
      .bind(JSON.stringify(list.slice(i, i + 5000)), c).run();
    removed += r.meta.changes;
  }
  await logEvent(env, 'admin_remove', null, 'admin', `${removed} of ${list.length} removed (c=${c})`).run();
  return json({ ok: true, removed, kept: list.length - removed });
}

async function requeue(env, b) {
  const n = N(b.n), c = C(b.c);
  const keep = b.keep_ckpt !== false;
  const r = await env.DB.prepare(
    `UPDATE exps SET state = 'todo', fails = 0, lease_id = NULL, lease_until = NULL,
       ck_gen = CASE WHEN ?3 THEN ck_gen ELSE NULL END, ck_iter = CASE WHEN ?3 THEN ck_iter ELSE 0 END,
       ck_kind = CASE WHEN ?3 THEN ck_kind ELSE NULL END
     WHERE n = ?1 AND c = ?2 AND state IN ('error', 'leased')`).bind(n, c, keep ? 1 : 0).run();
  await logEvent(env, 'admin_requeue', n, 'admin', `keep checkpoint: ${keep}`).run();
  return json({ ok: r.meta.changes === 1 });
}

async function setSettings(env, b) {
  const stmts = [];
  const put = (k, v) => stmts.push(env.DB.prepare('INSERT OR REPLACE INTO settings (k, v) VALUES (?1, ?2)').bind(k, v));
  if ('paused' in b) put('paused', b.paused ? '1' : '0');
  if ('dfprp_args' in b) {
    const list = (Array.isArray(b.dfprp_args) ? b.dfprp_args : String(b.dfprp_args || '').split(','))
      .map((a) => String(a).trim()).filter(Boolean);
    for (const a of list) if (!ARG_RE.test(a)) throw new HttpError(400, `dfprp option not allowed: ${a}`);
    put('dfprp_args', list.join(','));
  }
  if ('lease_seconds' in b) put('lease_seconds', String(int(b.lease_seconds, 'lease_seconds', 10, 86400)));
  if ('idle_seconds' in b) put('idle_seconds', String(int(b.idle_seconds, 'idle_seconds', 5, 3600)));
  if ('cpu_lease_seconds' in b) put('cpu_lease_seconds', String(int(b.cpu_lease_seconds, 'cpu_lease_seconds', 20, 86400)));
  if ('gpu_takes_cpu' in b) put('gpu_takes_cpu', b.gpu_takes_cpu ? '1' : '0');
  if (!stmts.length) throw new HttpError(400, 'nothing to set');
  stmts.push(logEvent(env, 'admin_settings', null, 'admin', JSON.stringify(b)));
  await env.DB.batch(stmts);
  return json({ ok: true, settings: await getSettings(env) });
}

async function status(env) {
  const t = now();
  const [counts, leased, errors, nres, prp, mism, recent, settings] = await Promise.all([
    env.DB.prepare('SELECT state, COUNT(*) AS k FROM exps GROUP BY state').all(),
    env.DB.prepare(`SELECT n, c, COALESCE(kind, 'gpu') AS kind, worker, iter, ck_iter, lease_until - ?1 AS expires_in, leases
                    FROM exps WHERE state = 'leased' ORDER BY n`).bind(t).all(),
    env.DB.prepare(`SELECT n, c, fails FROM exps WHERE state = 'error' ORDER BY n`).all(),
    env.DB.prepare('SELECT COUNT(*) AS k, MAX(id) AS last FROM results').first(),
    env.DB.prepare(`SELECT n, c, res64, worker, received_at FROM results WHERE status = 'P'`).all(),
    env.DB.prepare(`SELECT n, detail FROM events WHERE kind = 'MISMATCH' ORDER BY id DESC LIMIT 50`).all(),
    env.DB.prepare('SELECT id, t, kind, n, worker, detail FROM events ORDER BY id DESC LIMIT 20').all(),
    getSettings(env),
  ]);
  const by = {};
  for (const r of counts.results) by[r.state] = r.k;
  const next = await env.DB.prepare(`SELECT MIN(n) AS n FROM exps WHERE state = 'todo'`).first();
  // minutes per exponent by GPU model, from dfprp's own ms/iter (a resumed test's wall time covers only its last part)
  const gpus = await env.DB.prepare(
    `SELECT COALESCE(json_extract(line, '$.gpu_name'), json_extract(line, '$.cpu_name'), '?') AS gpu, COUNT(*) AS tests,
       ROUND(AVG(json_extract(line, '$.ms_per_iter') * n / 60000.0), 2) AS minutes_per_n,
       ROUND(AVG(json_extract(line, '$.ms_per_iter') * 4100000 / 60000.0), 2) AS minutes_at_4_1M,
       SUM(json_extract(line, '$.errors.gerbicz')) AS gerbicz_errors
     FROM results GROUP BY gpu ORDER BY tests DESC`).all();
  return json({
    ok: true, now: t, counts: by, next_todo: next.n, results: nres.k, last_result_id: nres.last,
    gpus: gpus.results, leased: leased.results, errors: errors.results, prp: prp.results, mismatches: mism.results,
    recent_events: recent.results, settings,
  });
}

async function oneExp(env, url) {
  const n = N(url.searchParams.get('n')), c = C(url.searchParams.get('c'));
  const [e, r] = await Promise.all([
    env.DB.prepare(`SELECT n, c, state, worker, iter, ck_iter, ck_parts, ck_bytes, lease_until - ?3 AS expires_in,
                      fails, leases, added_at, done_at FROM exps WHERE n = ?1 AND c = ?2`).bind(n, c, now()).first(),
    env.DB.prepare('SELECT id, line, worker, received_at FROM results WHERE n = ?1 AND c = ?2 ORDER BY id').bind(n, c).all(),
  ]);
  if (!e) return fail(404, 'not on the server');
  return json({ ok: true, exp: e, results: r.results.map((x) => ({ ...x, line: JSON.parse(x.line) })) });
}

async function results(env, url) {
  const since = int(url.searchParams.get('since') ?? 0, 'since', 0, 1e12);
  const r = await env.DB.prepare('SELECT id, line FROM results WHERE id > ?1 ORDER BY id LIMIT 5000').bind(since).all();
  const last = r.results.length ? r.results[r.results.length - 1].id : since;
  const body = r.results.map((x) => x.line + '\n').join('');
  return new Response(body, { headers: { 'content-type': 'text/plain; charset=utf-8', 'x-last-id': String(last), 'x-count': String(r.results.length) } });
}

async function events(env, url) {
  const since = int(url.searchParams.get('since') ?? 0, 'since', 0, 1e12);
  const limit = int(url.searchParams.get('limit') ?? 200, 'limit', 1, 2000);
  const r = await env.DB.prepare('SELECT id, t, kind, n, worker, detail FROM events WHERE id > ?1 ORDER BY id LIMIT ?2').bind(since, limit).all();
  return json({ ok: true, events: r.results });
}
