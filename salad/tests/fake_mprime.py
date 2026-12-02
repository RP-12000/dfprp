#!/usr/bin/env python3
# Test stand-in for mprime (no Prime95 needed): reads worktodo.txt in the -W directory, "tests" 2^n-c with a PRP
# loop that saves p_<n>_<c> every FAKE_SAVE_SECONDS and on SIGINT/SIGTERM, prints Prime95-style progress lines and
# appends a Prime95-style JSON line to results.json.txt with the true RES64 (3^(N-1) mod N), then idles like mprime.
# FAKE_MS_PER_ITER sets the speed.
import json
import os
import re
import signal
import sys
import time

import gmpy2

d = next((a[2:] for a in sys.argv[1:] if a.startswith('-W')), '.')
os.chdir(d)
line = re.search(r'PRP=1,2,(\d+),-(\d+)', open('worktodo.txt').read())
n, c = int(line.group(1)), int(line.group(2))
N = (1 << n) - c
save = f'p_{n}_{c}'
ms = 0.0 if n == 20011 else float(os.environ.get('FAKE_MS_PER_ITER', '0.2'))   # the self-test runs at full speed
every = float(os.environ.get('FAKE_SAVE_SECONDS', '2'))
i, x = 0, gmpy2.mpz(3)
if os.path.exists(save):
    a, b = open(save).read().split()
    i, x = int(a), gmpy2.mpz(b, 16)
    print(f'Resuming PRP test of 2^{n}-{c} at iteration {i}', flush=True)
stop = False


def on_sig(s, f):
    global stop
    stop = True


signal.signal(signal.SIGINT, on_sig)
signal.signal(signal.SIGTERM, on_sig)


def write():
    with open(save + '.tmp', 'w') as f:
        f.write(f'{i} {x.digits(16)}')
    os.replace(save + '.tmp', save)


last = time.time()
step = 1000
while i < n and not stop:
    k = min(step, n - i)
    x = gmpy2.powmod(x, 1 << k, N)
    i += k
    time.sleep(k * ms / 1000)
    if i % 10000 < step:
        print(f'[Worker #1] Iteration: {i} / {n} [{100 * i / n:.2f}%], ms/iter: {ms:.3f}, ETA: 00:01:00', flush=True)
    if time.time() - last >= every:
        write()
        last = time.time()
if stop:
    write()
    print('Stopping, save file written', flush=True)
    sys.exit(0)
res = int(gmpy2.powmod(3, N - 1, N))
r = {'status': 'C' if res != 1 else 'P', 'k': 1, 'b': 2, 'n': n, 'c': -c, 'worktype': 'PRP-3',
     'res64': '%016X' % (res & ((1 << 64) - 1)), 'residue-type': 1, 'res2048': '%0512X' % (res & ((1 << 2048) - 1)),
     'fft-length': 4096, 'error-code': '00000000', 'security-code': '00000000',
     'program': {'name': 'Prime95', 'version': '30.19', 'build': 20, 'port': 8},
     'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'errors': {'gerbicz': 0}}
with open('results.json.txt', 'a') as f:
    f.write(json.dumps(r) + '\n')
os.remove(save) if os.path.exists(save) else None
print('No work to do', flush=True)
while not stop:
    time.sleep(0.5)
