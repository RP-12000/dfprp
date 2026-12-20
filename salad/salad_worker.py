#!/usr/bin/env python3
# dfprp GPU worker for SaladCloud (works on any Linux machine with one NVIDIA GPU).
#
# Loop: ask the work server (salad/dispatch, a Cloudflare Worker) for an exponent, fetch its latest checkpoint if
# another machine already started it, run dfprp, upload every new checkpoint (dfprp writes one at each passed Gerbicz
# check, every B^2 iterations), send heartbeats, and send the result line when the test ends. A Salad "Batch" node can
# disappear at any moment without notice; the server then hands the exponent to another machine, which continues from
# the last uploaded checkpoint.
#
# Before taking any work it runs a self-test (known residues). A GPU that fails it never gets an exponent: the worker
# reports it, asks Salad for another node, and idles.
#
# Settings (environment variables):
#   DISPATCH_URL   https://dfprp-work.<account>.workers.dev        (required)
#   WORKER_TOKEN   the server's WORKER_TOKEN secret                 (required; a Salad environment variable)
#   DFPRP_NAME     name for the results, default "Boyan H"          (results get user = "NAME - GPU UUID")
#   DFPRP_EXE      default /opt/dfprp/dfprp
#   WORK_DIR       default /work
#   SELFTEST       full (default) | quick | off
#   DFPRP_BENCH    1 = before working, time n=4100021 (plain, --fused, --fp64 on full-rate FP64 GPUs) and report it
#   BENCH_N        the exponent DFPRP_BENCH times (default 4100021)
#   DFPRP_TUNE     1 = before working, run tools/tune.sh (about 6 minutes on a V100) and report its whole output
#   GPU_SLOTS      auto (default) | 1..8: tests run at once on the GPU. auto = 3 on full-rate FP64 GPUs when NVIDIA MPS
#                  works (V100 measured 12-02: 1.31x the n per hour with 2, 1.35x with 3, 4 no better), else 1. More
#                  than 1 needs MPS (without it 2 tests at once were slower than 1); no MPS or a failed check: 1 slot.
#   GPU_MPS        auto (default) | off: off = never start MPS (GPU_SLOTS > 1 then runs without it; tests only)
#   EXTRA_ARGS     extra dfprp options (tests only, e.g. "-B 30")
import base64
import gzip
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

VERSION = '1.1'
PROG = 'dfprp'
STOP = threading.Event()          # SIGTERM / SIGINT: stop the test, keep its checkpoint, give the lease back
# upload part size in base64 characters (the server takes at most 1,000,000), a multiple of 4
PART = max(1000, min(1000000, int(os.environ.get('CKPT_PART_CHARS') or 1000000))) // 4 * 4
SELFTEST_N = (20011, 'D6077DAFC085AB4C')
# RES64 after 3000 iterations from an independent double-float FFT program (same table as kaggle/kaggle_run.py):
# 32-bit digits and the 512K length
CROSS = {4200013: '7490970688C5F822', 4500013: '386AEF1A83E0FA7C', 4574401: '15011123C7996836',
         9000013: '6B4A2A630EE28A6F'}
ARG_RE = re.compile(r'^(-B (?:[1-9]\d{1,3})|--fp32|--fp64|--fused|-report [1-9]\d{2,7})$')


def env(k, default=None):
    v = os.environ.get(k)
    return v if v not in (None, '') else default


def say(text, level='INFO'):
    print(time.strftime('%Y-%m-%d %H:%M:%S UTC+0', time.gmtime()) + f' [{level}] {text}', flush=True)


def sleep(seconds):
    """sleeps, but wakes up at once on SIGTERM; returns True if it slept the whole time"""
    return not STOP.wait(max(0.0, seconds))


# ---------------------------------------------------------------- work server

class Lost(Exception):
    """the server gave this exponent to someone else (or it is finished)"""


class Api:
    def __init__(self, url, token):
        self.url = url.rstrip('/')
        self.token = token

    def call(self, method, path, obj=None, data=None, params=None, tries=None, raw=False, timeout=60):
        """retries network errors and 5xx/429 with backoff (tries=None: until it works or SIGTERM);
        returns (status, JSON or bytes); 401 is fatal"""
        url = self.url + path + ('?' + urllib.parse.urlencode(params) if params else '')
        body = json.dumps(obj).encode() if obj is not None else data
        delay, k = 2.0, 0
        while True:
            k += 1
            req = urllib.request.Request(url, data=body, method=method)
            req.add_header('authorization', 'Bearer ' + self.token)
            req.add_header('user-agent', f'dfprp-salad/{VERSION}')
            if obj is not None:
                req.add_header('content-type', 'application/json')
            elif data is not None:
                req.add_header('content-type', 'text/plain')
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    b = r.read()
                    return r.status, (b if raw else json.loads(b or b'{}'))
            except urllib.error.HTTPError as e:
                b = e.read()
                if e.code == 401:
                    raise SystemExit('the work server refused WORKER_TOKEN (401): check the Salad environment variable')
                if e.code < 500 and e.code != 429:
                    try:
                        return e.code, json.loads(b or b'{}')
                    except ValueError:
                        return e.code, {'ok': False, 'error': b[:200].decode('utf-8', 'replace')}
                err = f'HTTP {e.code}'
            except (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError, OSError) as e:
                err = str(getattr(e, 'reason', e))
            if tries is not None and k >= tries:
                raise ConnectionError(f'{method} {path}: {err}')
            if k in (1, 5) or k % 20 == 0:
                say(f'work server unreachable ({method} {path}: {err}); retrying', 'WARN')
            if not sleep(delay * (0.75 + 0.5 * random.random())):
                raise ConnectionError(f'{method} {path}: {err} (stopping)')   # a result stays in WORK_DIR/pending
            delay = min(delay * 2, 120.0)


# ---------------------------------------------------------------- dfprp

def parse(log):
    """(RES64, RES2048, verdict, ms/iter) from a dfprp log (as kaggle_run.parse)"""
    res64 = re.search(r'RES64 ([0-9A-F]{16})', log)
    res2048 = re.search(r'RES2048 ([0-9A-F]+)', log)
    verdict = re.search(r'is (a probable prime!|composite)', log)
    ms = re.search(r'\(([0-9.]+) ms/iter', log)
    return (res64.group(1) if res64 else None, res2048.group(1) if res2048 else None,
            verdict.group(1) if verdict else None, float(ms.group(1)) if ms else None)


def ckpt_header(blob):
    """(n, c, L, iter) from the first 32 bytes of a dfprp checkpoint"""
    if len(blob) < 32:
        return None
    return tuple(int.from_bytes(blob[8 * i:8 * i + 8], 'little') for i in range(4))


class Dfprp:
    def __init__(self, exe, dev, extra):
        self.exe, self.dev, self.extra = exe, dev, extra
        self.env = dict(os.environ)      # DFPRP_BACKEND=opencl is added if CUDA fails the self-test

    def run(self, args, cwd, timeout=None, logname='dfprp.log'):
        os.makedirs(cwd, exist_ok=True)
        path = os.path.join(cwd, logname)
        with open(path, 'w') as lf:
            try:
                r = subprocess.run([self.exe] + [str(a) for a in args] + ['-dev', self.dev], cwd=cwd, stdout=lf,
                                   stderr=subprocess.STDOUT, env=self.env, timeout=timeout)
                code = r.returncode
            except subprocess.TimeoutExpired:
                code = 'timeout'
        return code, open(path, errors='replace').read()

    def start(self, args, cwd, logname):
        lf = open(os.path.join(cwd, logname), 'w')
        p = subprocess.Popen([self.exe] + [str(a) for a in args] + ['-dev', self.dev] + self.extra, cwd=cwd,
                             stdout=lf, stderr=subprocess.STDOUT, env=self.env)
        lf.close()
        return p


def device_info(log):
    dev = re.search(r'device: ([^\n]+)', log or '')
    uu = re.search(r'uuid (GPU-[0-9a-fA-F-]+)', log or '')
    be = re.search(r'\| (CUDA|OpenCL)', log or '')
    return {'device': dev.group(1).strip() if dev else None, 'uuid': uu.group(1) if uu else None,
            'backend': be.group(1) if be else None, 'fp64_fast': 'full-rate FP64' in (log or '')}


def selftest(d, work, mode):
    """known residues; returns (ok, info, text). Tries CUDA first, then OpenCL."""
    tdir = os.path.join(work, 'selftest')
    report = []
    for backend in (None, 'opencl'):
        if backend:
            d.env['DFPRP_BACKEND'] = backend
        else:
            d.env.pop('DFPRP_BACKEND', None)
        n, want = SELFTEST_N
        code, log = d.run([n, 25, '-fresh', '-B', '30'] + d.extra, tdir, timeout=600, logname='n20011.log')
        info = device_info(log)
        got = parse(log)[0]
        report.append(f'[{backend or "default"}] n={n} RES64 {got} exit {code} '
                      + ('OK' if got == want else f'WRONG (expected {want})'))
        if got != want:
            report.append('    ' + '\n    '.join(log.strip().splitlines()[-6:]))
            continue
        ok = True
        if mode == 'full':
            for cn, cwant in CROSS.items():
                code, log2 = d.run([cn, 25, '-iters', 3000, '-report', 3000], tdir, timeout=600, logname=f'x{cn}.log')
                r = parse(log2)[0]
                report.append(f'    n={cn} 3000 iterations RES64 {r} ' + ('OK' if r == cwant else f'WRONG (expected {cwant})'))
                ok = ok and r == cwant
        if ok:
            return True, info, '\n'.join(report)
    d.env.pop('DFPRP_BACKEND', None)
    return False, info, '\n'.join(report)


def bench(d, work, info):
    """the timing the GPU-speed thread asked for: n=4100021, 20000 iterations, plain and --fused (twice each),
    --fp64 on full-rate FP64 GPUs"""
    bdir = os.path.join(work, 'bench')
    runs = [[], [], ['--fused'], ['--fused']] + ([['--fp64']] if info.get('fp64_fast') else [])
    lines = [f'device: {info.get("device")}']
    for k, extra in enumerate(runs):
        code, log = d.run([int(env('BENCH_N', 4100021)), 25, '-iters', 20000, '-report', 20000] + extra, bdir, timeout=900,
                          logname=f'bench{k}.log')
        keep = [l.split('] ', 1)[-1] for l in log.splitlines() if re.search(r'options:|done |RES64 ', l)]
        lines.append(f'--- {" ".join(extra) or "default"} (exit {code})')
        lines += ['    ' + l for l in keep]
    return '\n'.join(lines)


def tune(d, work):
    """tools/tune.sh (copied to the image as /opt/dfprp/tune.sh): option matrix, per-kernel times, 512K, utilisation,
    several tests at once; its whole output goes to the server as a 'bench' report"""
    script = env('TUNE_SCRIPT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tune.sh'))
    args = ['bash', script, d.exe, env('TUNE_N', '4280021')]
    tdir = os.path.join(work, 'tune')
    os.makedirs(tdir, exist_ok=True)
    try:
        p = subprocess.run(args, cwd=tdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=d.env,
                           timeout=float(env('TUNE_TIMEOUT', 3600)))
        out, code = p.stdout.decode(errors='replace'), p.returncode
    except subprocess.TimeoutExpired as e:
        out, code = (e.stdout or b'').decode(errors='replace') + '\n(timed out)', 'timeout'
    except OSError as e:
        out, code = str(e), 'error'
    return f'tune.sh {" ".join(args[2:])} (exit {code})\n{out}'


def chunks(text, size):
    """splits text at line ends into pieces of at most size characters (a longer line is cut)"""
    out, cur = [], ''
    for line in text.splitlines(keepends=True):
        while len(line) > size:
            if cur:
                out.append(cur)
                cur = ''
            out.append(line[:size])
            line = line[size:]
        if len(cur) + len(line) > size:
            out.append(cur)
            cur = ''
        cur += line
    if cur or not out:
        out.append(cur)
    return out


# ---------------------------------------------------------------- NVIDIA MPS (several tests on one GPU)

class Mps:
    """the MPS control daemon for this container: lets several dfprp processes share the GPU at the same time"""

    def __init__(self, d, work):
        self.d = d
        self.exe = env('MPS_CONTROL') or shutil.which('nvidia-cuda-mps-control')
        self.pipe = os.path.join(work, 'mps', 'pipe')
        self.logdir = os.path.join(work, 'mps', 'log')
        self.running = False

    def start(self):
        """(ok, why)"""
        if not self.exe:
            return False, 'nvidia-cuda-mps-control not found'
        if self.d.env.get('DFPRP_BACKEND') == 'opencl':
            return False, 'OpenCL backend (MPS is CUDA only)'
        os.makedirs(self.pipe, exist_ok=True)
        os.makedirs(self.logdir, exist_ok=True)
        e = {**self.d.env, 'CUDA_MPS_PIPE_DIRECTORY': self.pipe, 'CUDA_MPS_LOG_DIRECTORY': self.logdir}
        try:
            r = subprocess.run([self.exe, '-d'], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as ex:
            return False, f'cannot start the MPS daemon: {ex}'
        if r.returncode != 0:
            return False, f'MPS daemon exit {r.returncode}: {r.stdout.decode(errors="replace").strip()[:200]}'
        self.d.env.update(CUDA_MPS_PIPE_DIRECTORY=self.pipe, CUDA_MPS_LOG_DIRECTORY=self.logdir)
        self.running = True
        return True, 'MPS daemon started'

    def stop(self):
        if not self.running:
            return
        try:
            subprocess.run([self.exe], input=b'quit\n', env=self.d.env, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            pass
        self.running = False
        for k in ('CUDA_MPS_PIPE_DIRECTORY', 'CUDA_MPS_LOG_DIRECTORY'):
            self.d.env.pop(k, None)


def concurrent_check(d, work, k):
    """the self-test exponent k times at once (under MPS); returns (ok, text)"""
    n, want = SELFTEST_N
    out = [None] * k

    def one(i):
        out[i] = d.run([n, 25, '-fresh', '-B', '30'] + d.extra, os.path.join(work, f'mpscheck{i}'), timeout=600,
                       logname='n20011.log')
    th = [threading.Thread(target=one, args=(i,)) for i in range(k)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    got = [parse(log)[0] if log else None for code, log in out]
    ok = all(g == want for g in got)
    return ok, f'{k} at once: RES64 ' + ', '.join(str(g) for g in got) + (' OK' if ok else f' (expected {want})')


def setup_slots(d, work, info):
    """(slots, Mps or None, text for the log)"""
    want = (env('GPU_SLOTS', 'auto') or 'auto').strip().lower()
    if want == 'auto':
        k = 3 if info.get('fp64_fast') else 1
        why = 'auto: full-rate FP64 GPU' if k > 1 else 'auto: 1 (not a full-rate FP64 GPU)'
    else:
        try:
            k = max(1, min(8, int(want)))
        except ValueError:
            k, want = 1, '1'
        why = f'GPU_SLOTS={k}'
    if k == 1:
        return 1, None, why
    if (env('GPU_MPS', 'auto') or 'auto').strip().lower() == 'off':
        return k, None, f'{why}; MPS off, {k} slots without it'
    mps = Mps(d, work)
    ok, msg = mps.start()
    if not ok:
        return 1, None, f'{why}; {msg}; 1 slot'
    ok, text = concurrent_check(d, os.path.join(work, 'selftest'), k)
    if not ok:
        mps.stop()
        return 1, None, f'{why}; {msg}; check under MPS failed ({text}); MPS stopped, 1 slot'
    return k, mps, f'{why}; {msg}; {text}; {k} slots'


# ---------------------------------------------------------------- Salad

def salad_reallocate(reason):
    """asks Salad for another node (Instance Metadata Service); False when not on Salad"""
    if not env('SALAD_MACHINE_ID'):
        return False
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # IMDS must not go through a proxy
        req = urllib.request.Request('http://169.254.169.254/v1/reallocate', method='POST',
                                     data=json.dumps({'reason': reason[:200]}).encode(),
                                     headers={'Content-Type': 'application/json', 'Metadata': 'true'})
        opener.open(req, timeout=10).read()
        return True
    except Exception as e:
        say(f'Salad reallocate failed: {e}', 'WARN')
        return False


# ---------------------------------------------------------------- one exponent

class Job:
    def __init__(self, w, lease, slot=0):
        self.w, self.api = w, w.api
        self.slot = slot
        self.n, self.c, self.lease = lease['n'], lease['c'], lease['lease']
        self.hb = max(3, int(lease.get('heartbeat_seconds') or 60))
        self.args = [a for a in lease.get('args') or [] if ARG_RE.match(a)]
        self.ck = lease.get('ckpt')
        self.dir = os.path.join(w.work, 'job' if slot == 0 else f'job{slot}')
        self.ckfile = os.path.join(self.dir, f'{PROG}_{self.n}_{self.c}.ckpt')
        self.logname = f'{PROG}_{self.n}.log'
        self.uploaded_iter = int(self.ck['iter']) if self.ck else 0
        self.lost = threading.Event()
        self.up_lock = threading.Lock()

    def ids(self):
        return {'n': self.n, 'c': self.c, 'lease': self.lease}

    # -- checkpoint in
    def prepare(self):
        os.makedirs(self.dir, exist_ok=True)
        for f in os.listdir(self.dir):   # files of other exponents (a test this node gave up or lost)
            if not f.startswith((f'{PROG}_{self.n}_{self.c}.', self.logname)):
                os.remove(os.path.join(self.dir, f))
        local = None
        if os.path.exists(self.ckfile):  # the same node restarted (Salad keeps the disk on a restart)
            with open(self.ckfile, 'rb') as f:
                h = ckpt_header(f.read(32))
            if h and h[0] == self.n and h[1] == self.c:
                local = h[3]
        if self.ck and (local is None or local < int(self.ck['iter'])):
            blob = self.download()
            if blob is None:
                return False
            with open(self.ckfile + '.dl', 'wb') as f:
                f.write(blob)
            os.replace(self.ckfile + '.dl', self.ckfile)
            say(f'n={self.n}: continuing from the uploaded checkpoint at iteration {self.ck["iter"]}')
        elif local is not None:
            say(f'n={self.n}: continuing from this disk\'s checkpoint at iteration {local}')
        return True

    def download(self):
        ck = self.ck
        parts = []
        for k in range(int(ck['parts'])):
            st, b = self.api.call('GET', '/api/ckpt', params={**self.ids(), 'part': k}, raw=True)
            if st != 200:
                say(f'n={self.n}: checkpoint part {k} not available ({st}); lease lost?', 'WARN')
                return None
            parts.append(b)
        text = b''.join(parts)
        try:
            gz = base64.b64decode(text, validate=True) if len(text) == int(ck.get('chars') or len(text)) else b''
        except ValueError:
            gz = b''
        bad = None
        if len(gz) != int(ck['bytes']) or hashlib.sha256(gz).hexdigest() != ck['sha256']:
            bad = 'size or SHA-256 differs'
        else:
            try:
                blob = gzip.decompress(gz)
                h = ckpt_header(blob)
                if not h or h[0] != self.n or h[1] != self.c or h[3] != int(ck['iter']):
                    bad = f'header {h} does not match n={self.n} c={self.c} iter={ck["iter"]}'
            except (OSError, EOFError) as e:
                bad = f'gzip: {e}'
        if bad:
            say(f'n={self.n}: the stored checkpoint is damaged ({bad}); the server drops it', 'WARN')
            self.api.call('POST', '/api/fail', {**self.ids(), 'worker': self.w.slot_who(self.slot),
                                                'reason': f'damaged checkpoint: {bad}', 'bad_ckpt': True})
            return None
        return blob

    # -- checkpoint out
    def upload(self, final=False):
        """sends dfprp's newest checkpoint if it is newer than the last one sent"""
        with self.up_lock:
            try:
                with open(self.ckfile, 'rb') as f:
                    blob = f.read()
            except OSError:
                return
            h = ckpt_header(blob)
            if not h or h[0] != self.n or h[1] != self.c or h[3] <= self.uploaded_iter:
                return
            gz = gzip.compress(blob, 6)
            b64 = base64.b64encode(gz)
            gen = uuid.uuid4().hex
            tries = 3 if final else None
            try:
                for k in range(0, len(b64), PART):
                    st, r = self.api.call('PUT', '/api/ckpt', data=b64[k:k + PART], tries=tries,
                                          params={**self.ids(), 'gen': gen, 'part': k // PART}, timeout=120)
                    if st == 409 or not r.get('ok'):
                        if r.get('lost'):
                            self.lost.set()
                        say(f'n={self.n}: checkpoint upload refused: {r}', 'WARN')
                        return
                st, r = self.api.call('POST', '/api/ckpt/commit', tries=tries, obj={
                    **self.ids(), 'gen': gen, 'parts': (len(b64) + PART - 1) // PART, 'chars': len(b64),
                    'bytes': len(gz), 'sha256': hashlib.sha256(gz).hexdigest(), 'iter': h[3]})
            except ConnectionError as e:
                say(f'n={self.n}: checkpoint at iteration {h[3]} not uploaded ({e})', 'WARN')
                return
            if r.get('ok'):
                self.uploaded_iter = h[3]
                say(f'n={self.n}: checkpoint at iteration {h[3]} uploaded ({len(gz) / 1e6:.2f} MB)')
            elif r.get('lost'):
                self.lost.set()
            else:
                say(f'n={self.n}: checkpoint commit refused: {r}', 'WARN')

    def progress_iter(self):
        try:
            with open(os.path.join(self.dir, self.logname), 'rb') as f:
                f.seek(max(0, os.path.getsize(f.name) - 4096))
                m = re.findall(rb'iter (\d+)/', f.read())
            return int(m[-1]) if m else self.uploaded_iter
        except OSError:
            return self.uploaded_iter

    # -- run
    def run(self):
        """'done', 'lost', 'stopped' or 'failed'"""
        if not self.prepare():
            return 'lost'
        t0 = time.time()
        p = self.w.d.start([self.n, self.c, '-report', 100000] + self.args, self.dir, self.logname)
        say(f'n={self.n}: started ({" ".join(self.args) or "default options"})')
        uploader = None
        last_hb = time.time()
        last_ck = None
        while p.poll() is None:
            if STOP.wait(2) or self.w.halt.is_set():
                break
            try:
                st = os.stat(self.ckfile)
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                sig = None
            if sig and sig != last_ck and (uploader is None or not uploader.is_alive()):
                last_ck = sig
                uploader = threading.Thread(target=self.upload, daemon=True)
                uploader.start()
            if time.time() - last_hb >= self.hb:
                last_hb = time.time()
                try:
                    st, r = self.api.call('POST', '/api/heartbeat', {**self.ids(), 'iter': self.progress_iter()},
                                          tries=2, timeout=30)
                    if r.get('lost'):
                        self.lost.set()
                except ConnectionError:
                    pass   # keep computing; the server may be back before the lease runs out
            if self.lost.is_set():
                break
        if p.poll() is None:   # SIGTERM, lease lost, or another slot found this GPU bad
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            if self.lost.is_set():
                say(f'n={self.n}: the server gave this exponent to another machine (or it is finished); dropped', 'WARN')
                return 'lost'
            if uploader:
                uploader.join(20)
            self.upload(final=True)
            try:
                self.api.call('POST', '/api/release', self.ids(), tries=2, timeout=10)
            except ConnectionError:
                pass
            say(f'n={self.n}: stopped; checkpoint at iteration {self.uploaded_iter} is on the server')
            return 'stopped'
        if uploader:
            uploader.join(60)
        secs = time.time() - t0
        log = open(os.path.join(self.dir, self.logname), errors='replace').read()
        res64, res2048, verdict, ms = parse(log)
        if not res64 or not verdict or p.returncode != 0:
            tail = '\n'.join(log.strip().splitlines()[-15:])
            say(f'n={self.n}: dfprp failed (exit {p.returncode}):\n{tail}', 'WARN')
            bad_ck = 'resumed from' in log and ('FATAL' in log or 'too many errors' in log)
            try:
                os.remove(self.ckfile)   # do not resume a run that failed from the same local file
            except OSError:
                pass
            self.api.call('POST', '/api/fail', {**self.ids(), 'worker': self.w.slot_who(self.slot), 'bad_ckpt': bad_ck,
                                                'reason': f'exit {p.returncode}: {tail[-2500:]}'})
            return 'failed'
        if 'carryFused: a work-group waited too long' in log:   # redone without --fused: right, ~3% slower
            self.w.report('note', f'carryFused fallback (slots {self.w.slots})', self.n)
        self.w.submit(self.result(log, res64, res2048, verdict, ms, secs), self.lease)
        for f in os.listdir(self.dir):
            os.remove(os.path.join(self.dir, f))
        return 'done'

    def result(self, log, res64, res2048, verdict, ms, secs):
        info = device_info(log)
        cs = re.search(r'checksum ([0-9A-F]{8})', log)
        ver = re.search(r'Starting dfprp v([0-9.]+)', log)
        fl = re.search(r' L=(\d+) ', log)
        name = self.w.name
        d = {'n': self.n, 'k': 1, 'b': 2, 'c': -self.c, 'worktype': 'PRP-3', 'residue-type': 1,
             'status': 'P' if verdict.startswith('a probable') else 'C', 'res64': res64, 'res2048': res2048,
             'program': PROG, 'backend': info['backend'], 'gpu': int(self.w.d.dev),
             'gpu_uuid': info['uuid'], 'gpu_name': (info['device'] or '').split(' |')[0] or None,
             'version': ver.group(1) if ver else None,
             'checksum': cs.group(1) if cs else None, 'fft-length': int(fl.group(1)) if fl else None,
             'proof': {'version': None, 'power': None, 'hashsize': None, 'md5': None},
             'errors': {'gerbicz': len(re.findall(r'Gerbicz check FAILED', log))},
             'seconds': round(secs, 1), 'ms_per_iter': ms,
             'timestamp': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
             'user': name + (' - ' + info['uuid'] if info['uuid'] else '')}
        if self.w.slots > 1:
            d['gpu_slots'] = self.w.slots   # tests running at once on this GPU (ms_per_iter is per test)
        say(f'n={self.n} {"PRP!" if d["status"] == "P" else "composite"} RES64 {res64} ({secs / 60:.1f} min here)')
        return d


# ---------------------------------------------------------------- the worker

class Worker:
    def __init__(self):
        url, token = env('DISPATCH_URL'), env('WORKER_TOKEN')
        if not url or not token:
            raise SystemExit('set DISPATCH_URL and WORKER_TOKEN')
        self.api = Api(url, token)
        self.name = (env('DFPRP_NAME', 'Boyan H') or '').strip() or 'ANONYMOUS'
        self.work = env('WORK_DIR', '/work')
        self.d = Dfprp(env('DFPRP_EXE', '/opt/dfprp/dfprp'), env('DFPRP_DEV', '0'), shlex.split(env('EXTRA_ARGS', '')))
        self.who = self.name
        self.pending = os.path.join(self.work, 'pending')
        os.makedirs(self.pending, exist_ok=True)
        self.slots = 1
        self.halt = threading.Event()     # a slot found this GPU bad: every slot stops
        self.bad = None
        self.lock = threading.Lock()      # pending results and the failure list are shared by the slots
        self.failed = []                  # exponents that failed on this GPU since the last success

    def slot_who(self, slot):
        # near the front: the server keeps the first 200 characters of a worker name
        return self.who if self.slots == 1 else self.who.replace(' | ', f' | slot {slot} | ', 1)

    def nap(self, seconds):
        """sleeps, but wakes up on SIGTERM or when another slot stopped the worker; True if it slept it all"""
        end = time.time() + max(0.0, seconds)
        while time.time() < end:
            if STOP.is_set() or self.halt.is_set():
                return False
            self.halt.wait(min(1.0, end - time.time()))
        return not (STOP.is_set() or self.halt.is_set())

    def submit(self, result, lease):
        """keeps the result on disk until the server has it (a restart on the same node sends it then)"""
        path = os.path.join(self.pending, f'{result["n"]}_{int(time.time() * 1000)}.json')
        with open(path + '.tmp', 'w') as f:
            json.dump({'result': result, 'lease': lease}, f)
        os.replace(path + '.tmp', path)
        self.flush_pending()

    def flush_pending(self):
        with self.lock:
            return self._flush_pending()

    def _flush_pending(self):
        for f in sorted(os.listdir(self.pending)):
            if not f.endswith('.json'):
                continue
            path = os.path.join(self.pending, f)
            try:
                p = json.load(open(path))
            except ValueError:
                os.rename(path, path + '.bad')
                continue
            r = p['result']
            try:
                st, ans = self.api.call('POST', '/api/result', {'n': r['n'], 'c': -r['c'], 'lease': p.get('lease'),
                                                                'worker': self.who, 'result': r})
            except ConnectionError:
                return False
            if st == 200 and ans.get('ok'):
                os.remove(path)
                extra = ' (MISMATCH with an earlier result!)' if ans.get('mismatch') else ''
                say(f'n={r["n"]}: result sent{extra}')
            else:
                say(f'n={r["n"]}: result refused ({st} {ans}); kept in {path}.refused', 'ERROR')
                os.rename(path, path + '.refused')
        return True

    def report(self, kind, detail, n=None):
        try:
            self.api.call('POST', '/api/report', {'worker': self.who, 'kind': kind, 'detail': detail, 'n': n},
                          tries=5, timeout=30)
        except ConnectionError:
            pass

    def slot_loop(self, slot):
        who = self.slot_who(slot)
        while not (STOP.is_set() or self.halt.is_set()):
            self.flush_pending()
            try:
                st, lease = self.api.call('POST', '/api/lease', {'worker': who})
            except ConnectionError:
                break
            if self.halt.is_set():   # got one just as another slot stopped the worker: hand it back
                if lease.get('ok') and lease.get('lease'):
                    try:
                        self.api.call('POST', '/api/release', {'n': lease['n'], 'c': lease['c'],
                                                               'lease': lease['lease']}, tries=2, timeout=10)
                    except ConnectionError:
                        pass
                break
            if not lease.get('ok') or 'wait' in lease:
                why = lease.get('reason') or lease.get('error')
                say(f'[slot {slot}] no exponent for now ({why}); asking again in {lease.get("wait", 60)} s')
                self.nap(lease.get('wait', 60) * (0.8 + 0.4 * random.random()))
                continue
            say(f'[slot {slot}] got n={lease["n"]}'
                + (f' (checkpoint at iteration {lease["ckpt"]["iter"]})' if lease.get('ckpt') else ''))
            try:
                outcome = Job(self, lease, slot).run()
            except ConnectionError:
                break
            with self.lock:
                if outcome == 'failed':
                    self.failed.append(lease['n'])
                    # one exponent failing again and again is that exponent's problem (the server parks it after 3
                    # failures); failures on different exponents mean this GPU is bad
                    if len(self.failed) >= 3 and len(set(self.failed)) >= 2 and not self.bad:
                        self.bad = f'dfprp failed {len(self.failed)} times in a row on this GPU ' \
                                   f'(n = {sorted(set(self.failed))})'
                        self.halt.set()
                elif outcome == 'done':
                    self.failed = []

    def bad_node(self, why):
        say(f'this GPU is not usable: {why}', 'ERROR')
        self.report('bad_node', why)
        if salad_reallocate(f'dfprp: {why}'[:200]):
            say('asked Salad for another node')
        # idle instead of exiting at once: a container that keeps failing and restarting breaks Salad's terms (6.19)
        sleep(float(env('BAD_NODE_SLEEP', 3600)))
        sys.exit(1)

    def main(self):
        say(f'dfprp Salad worker {VERSION}; work server {self.api.url}; results as "{self.name} - GPU UUID" (the UUID is printed after the self-test)')
        self.flush_pending()
        mode = env('SELFTEST', 'full')
        info = {}
        if mode != 'off':
            ok, info, text = selftest(self.d, self.work, mode)
            say('self-test:\n' + text)
            if not ok:
                self.who = f'{self.name} | {info.get("uuid")} | {env("SALAD_MACHINE_ID", socket.gethostname())}'
                self.report('selftest_failed', text)
                self.bad_node('self-test failed')
        self.who = f'{self.name} | {info.get("uuid") or "?"} | {info.get("device") or "?"} | ' \
                   f'{env("SALAD_MACHINE_ID", socket.gethostname())}'
        say(f'GPU: {info.get("uuid") or "?"} | {info.get("device") or "?"}')
        backend = self.d.env.get('DFPRP_BACKEND') or info.get('backend') or 'default'
        self.report('start', f'worker {VERSION}, backend {backend}, self-test {mode}')
        if env('DFPRP_BENCH') == '1':
            text = bench(self.d, self.work, info)
            say('benchmark:\n' + text)
            self.report('bench', text)
        if env('DFPRP_TUNE') == '1':
            say('running tools/tune.sh (about 6 minutes)')
            text = tune(self.d, self.work)
            say('tune.sh:\n' + text)
            parts = chunks(text, 3800)   # the server keeps at most 4000 characters per report
            for k, part in enumerate(parts):
                self.report('bench', f'tune part {k + 1}/{len(parts)}\n{part}')
        self.slots, mps, text = setup_slots(self.d, self.work, info)
        say(f'GPU slots: {text}')
        self.report('note', f'GPU slots: {text}')
        threads = [threading.Thread(target=self.slot_loop, args=(k,), name=f'slot{k}', daemon=True)
                   for k in range(self.slots)]
        for t in threads:
            t.start()
            if self.slots > 1:
                self.nap(5)   # stagger the leases a little
        for t in threads:
            while t.is_alive():
                t.join(1)
        if mps:
            mps.stop()
        if self.bad:
            self.bad_node(self.bad)
        self.flush_pending()
        say('stopped')


def main():
    def on_signal(sig, frame):
        say(f'signal {sig}: stopping (the checkpoint goes to the server, the exponent back to the queue)')
        STOP.set()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    Worker().main()


if __name__ == '__main__':
    main()
