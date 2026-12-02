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

## Files

| File | What |
|---|---|
| `Dockerfile` | the image Salad runs (CUDA 12.8 base, dfprp built with CUDA + OpenCL, Python worker; ~150 MB) |
| `salad_worker.py` | the worker (Python 3 standard library only) |
| `dispatch/worker.js`, `schema.sql`, `wrangler.toml` | the work server |
| `admin.py` | command line for the server: add exponents, status, fetch results, pause |
| `tests/` | server tests and end-to-end tests with a real dfprp (CPU OpenCL build) |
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

`DFPRP_TUNE=1` runs `tools/tune.sh` once before taking work (about 6 minutes on a V100) and sends its whole output
to the server as `bench` events ("tune part i/k"); read them with `admin.py events`. The worker then works as usual.

Several tests on one GPU: on a full-rate FP64 GPU (V100, A100, ...) the worker starts NVIDIA MPS inside the container,
checks the self-test exponent 3 times at once under it, and then runs 3 tests at the same time (a V100 does about 1.35x
the exponents per hour that way; without MPS several tests at once are slower). Other GPUs, no MPS, or a failed check:
1 test. `GPU_SLOTS=1..8` sets the number. Results then carry `gpu_slots`, and `admin.py status` shows such a GPU as
"<model> x3" with the minutes per exponent of the whole GPU. Each slot works in WORK_DIR/job, job1, job2.

## Testing

```
cd salad/dispatch && npm install && cd ../..
python -m unittest salad/tests/test_api.py -v                       # work server, no GPU needed
DFPRP_EXE=/path/to/dfprp python -m unittest salad/tests/test_e2e.py -v  # real dfprp; needs gmpy2
```
Without a GPU, build a test dfprp for PoCL (CPU OpenCL) with `CL_DEVICE_TYPE_GPU` replaced by `CL_DEVICE_TYPE_ALL`
in `gpu_backend.h`, as the workflow does.
