# dfprp on SaladCloud

Runs dfprp on rented consumer GPUs at SaladCloud's cheapest "Batch" priority. Batch nodes are home PCs that can
disappear at any moment without notice, so the work is organised around that:

```
 Salad container (one GPU)                         Cloudflare Worker + D1  (salad/dispatch, free plan)
 ─────────────────────────                         ─────────────────────────────────────────────────
 salad_worker.py                                   queue of exponents, leases, checkpoints, results
   1. self-test (known residues)  ── report ──────▶ events
   2. lease an exponent           ◀──────────────── smallest n not started (or one whose lease ran out)
   3. download its checkpoint     ◀──────────────── latest checkpoint, if another node started it
   4. run dfprp; every new checkpoint (each passed Gerbicz check) ──▶ stored, gzip + base64, in 1 MB parts
      heartbeat every minute      ──────────────▶ lease extended (10 min without one: another node takes over)
   5. result line                 ──────────────▶ kept forever (duplicates too); n marked done
```

* A node that vanishes loses at most the iterations since its last checkpoint (dfprp writes one every B² = 1,000,000
  iterations, about 1.5 minutes on an RTX 2070 at n ≈ 4.1M; `admin.py set --args "-B 500"` makes it every 250,000).
* On SIGTERM (a Salad stop) the worker uploads the newest checkpoint and hands the exponent back at once.
* A GPU that fails the self-test never gets work: the worker reports it, asks Salad for another node and idles (a
  container that keeps failing and restarting would break Salad's terms, §6.19).
* CUDA first; if the host driver is too old for NVRTC 12.8's PTX, the self-test fails and the worker switches to
  NVIDIA's OpenCL driver.
* Checkpoints are checked end to end (SHA-256 of the data, dfprp's header n/c/iteration); a damaged one is dropped
  and the test starts over.
* A result that cannot be sent is kept in `WORK_DIR/pending` and sent when the server is back.
* Results are the same lines as the Kaggle runner's `results.json.txt` (`user` = "NAME - GPU UUID"), plus
  `gpu_name` and `errors.gerbicz`.

## Vast.ai, and Prime95 on the spare CPU cores

The same image runs on Vast.ai (template: this image, Docker ENTRYPOINT launch mode, environment variables
`DISPATCH_URL`, `WORKER_TOKEN`, `DFPRP_NAME`; about 8 GB disk). Off Salad the worker **exits after 30 minutes with no
work** (`IDLE_EXIT_MINUTES`) and **at once when the GPU fails its self-test**, so a rented machine stops costing GPU
time; destroy the instance afterwards (a stopped one still pays for its disk).

**CPU slots.** Rented GPU machines come with idle CPU cores. With `CPU_WORKERS=auto` (the default) the worker runs
Prime95 (mprime) on half the container's vCPUs less one (none if that is under 2), one exponent per slot, at nice 19
so the GPU's feeder thread is never starved:

* mprime is **downloaded when the container starts**, from GIMPS, and used only if its SHA-256 equals the one
  mersenne.org publishes (`p95v3019b20.linux64.tar.gz`, `4ce2377e…cdca601`); it is not part of the image.
* Before taking work, mprime must reproduce dfprp's self-test residue (2^20011−25, RES64 `D6077DAFC085AB4C`, PRP-3,
  residue type 1); otherwise the CPU slots stay off and the GPU carries on alone.
* The server hands CPU slots the **largest** waiting n and GPUs the smallest. Prime95 save files (`p_<n>_<c>`) are
  uploaded every 15 minutes and on SIGTERM; another CPU slot (on any machine) continues from them. A GPU never gets a
  Prime95 file: when the GPU has nothing else left it **takes over the CPU test that is least far along** (below 95 %)
  and starts it afresh, since it is ~50× faster; the CPU slot drops it at its next heartbeat. `admin.py set
  --gpu-takes-cpu 0` turns that off.
* CPU leases last 30 minutes with a heartbeat every 5 (fewer D1 writes on the free plan).
* Results have `program` "Prime95", `cpu_name`, `user` "NAME - <GPU UUID>-CPU", and Prime95's own JSON line under
  `prime95` (with `error-code`, `security-code`). Proof files are off (`ProofPower=0`): the server has nowhere to
  keep them.

A server made before the CPU slots needs one change first (new columns):
`npx wrangler d1 execute dfprp-work --remote --file migrate_cpu.sql`, then `npx wrangler deploy`. An old server
would hand a CPU slot an ordinary lease; the worker notices (no `kind` in the answer), gives it back and turns the
CPU slots off.

## Files

| File | What |
|---|---|
| `Dockerfile` | the image Salad runs (CUDA 12.8 base, dfprp built with CUDA + OpenCL, Python worker; ~150 MB) |
| `salad_worker.py` | the worker (Python 3 standard library only) |
| `dispatch/worker.js`, `schema.sql`, `wrangler.toml` | the work server |
| `admin.py` | command line for the server: add exponents, status, fetch results, pause |
| `dispatch/migrate_cpu.sql` | one-time change for a server made before the CPU slots |
| `tests/` | server tests, end-to-end tests with a real dfprp (CPU OpenCL build), CPU-slot tests (`fake_mprime.py`, or a real mprime with `MPRIME_EXE`) |
| `../.github/workflows/salad-image.yml` | runs the tests, then publishes `ghcr.io/<owner>/dfprp-salad` |

## Setting up

1. **Work server** (Cloudflare account, free plan; from `salad/dispatch`):
   ```
   npm install
   npx wrangler login
   npx wrangler d1 create dfprp-work          # paste the database_id into wrangler.toml
   npx wrangler d1 execute dfprp-work --remote --file schema.sql
   npx wrangler secret put WORKER_TOKEN       # a long random string; the containers send it
   npx wrangler secret put ADMIN_TOKEN        # another one, for admin.py only
   npx wrangler deploy                        # prints https://dfprp-work.<account>.workers.dev
   ```
2. **Exponents:** `python admin.py add exponents.txt` (only ones nobody else is testing).
3. **Image:** pushing to master runs the workflow; then make the package public once (GitHub → the repository's
   Packages → dfprp-salad → Package settings → Change visibility → Public), so Salad can pull it without a token.
4. **Salad container group:** image `ghcr.io/rp-12000/dfprp-salad:latest`; priority Batch; GPU classes: only the
   cheap ones; 2 vCPU, 4 GB RAM; no container gateway; environment variables `DISPATCH_URL`, `WORKER_TOKEN`,
   `DFPRP_NAME` (and `DFPRP_BENCH=1` on the first one to time the card). Start with 1 replica, check
   `admin.py status` and `admin.py events`, then add replicas.

Stop the container group when the queue is empty: idle containers are billed too.

## Testing

```
cd salad/dispatch && npm install && cd ../..
python -m unittest salad/tests/test_api.py -v                       # work server, no GPU needed
DFPRP_EXE=/path/to/dfprp python -m unittest salad/tests/test_e2e.py -v  # real dfprp; needs gmpy2
DFPRP_EXE=/path/to/dfprp python -m unittest salad/tests/test_cpu.py -v  # CPU slots (MPRIME_EXE=real mprime optional)
```
Without a GPU, build a test dfprp for PoCL (CPU OpenCL) with `CL_DEVICE_TYPE_GPU` replaced by `CL_DEVICE_TYPE_ALL`
in `gpu_backend.h`, as the workflow does.
