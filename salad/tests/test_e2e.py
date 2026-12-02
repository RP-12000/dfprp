# End-to-end test: the real work server (wrangler dev + local D1), real salad_worker.py processes and a real dfprp
# build, on small exponents. Checks every residue against an independent computation (gmpy2: 3^(N-1) mod N).
#
#   DFPRP_EXE=/path/to/dfprp python -m unittest salad/tests/test_e2e.py -v
#
# Without a GPU, build dfprp for a CPU OpenCL driver (PoCL) with CL_DEVICE_TYPE_GPU changed to CL_DEVICE_TYPE_ALL in
# gpu_backend.h (test build only). Scenarios: normal runs with several workers; a GPU that fails the self-test; an
# exponent that always fails; a node killed without notice (another node continues from the uploaded checkpoint);
# SIGTERM (checkpoint uploaded, exponent handed back at once); a damaged checkpoint on the server; a restart on the
# same node; the server down while a result is due; 3 tests at once on one GPU under (a stand-in for) NVIDIA MPS.
import json
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Server, WORKER_TOKEN  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(os.path.dirname(HERE), 'salad_worker.py')
EXE = os.environ.get('DFPRP_EXE', '')
LONG = [80021, 80039, 80051, 80071]          # about a minute each on a CPU; checkpoints every 10,000 iterations
SHORT = [30011, 30013, 40009, 50021, 60013, 30047]
FAIL_N = 30029                               # the wrapper makes dfprp fail on this one
SLOT_N = [30059, 30071, 30089, 40013, 40031, 50023]   # for the worker with 3 GPU slots


def ref64(n):
    import gmpy2
    N = (1 << n) - 25
    return n, '%016X' % (int(gmpy2.powmod(3, N - 1, N)) & ((1 << 64) - 1))


def wait(pred, timeout, what):
    t = time.time()
    while time.time() - t < timeout:
        v = pred()
        if v:
            return v
        time.sleep(1)
    raise AssertionError(f'timed out after {timeout} s waiting for {what}')


@unittest.skipUnless(EXE and os.path.exists(EXE), 'set DFPRP_EXE to a dfprp build')
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='dfprp-e2e-')
        cls.pool = multiprocessing.Pool(2)
        cls.refs = cls.pool.map_async(ref64, LONG + SHORT + SLOT_N)
        cls.srv = Server()
        cls.procs = []
        # wrapper: the real dfprp, except that n = FAIL_N always fails
        cls.flaky = os.path.join(cls.tmp, 'flaky_dfprp')
        with open(cls.flaky, 'w') as f:
            f.write(f'#!/bin/sh\nif [ "$1" = "{FAIL_N}" ]; then echo "2026-01-01 00:00:00 UTC+0 [FATAL] simulated '
                    f'failure"; exit 4; fi\nexec {EXE} "$@"\n')
        # a "GPU" that computes wrong residues
        cls.badgpu = os.path.join(cls.tmp, 'bad_dfprp')
        with open(cls.badgpu, 'w') as f:
            f.write('#!/bin/sh\necho "2026-01-01 00:00:00 UTC+0 [INFO] device: Broken GPU | OpenCL | uuid GPU-bad"\n'
                    'echo "2026-01-01 00:00:00 UTC+0 [INFO] RES64 0123456789ABCDEF"\n'
                    'echo "2026-01-01 00:00:00 UTC+0 [INFO] 2^20011-25 is composite"\n')
        os.chmod(cls.flaky, 0o755)
        os.chmod(cls.badgpu, 0o755)
        cls.srv.admin('POST', '/admin/settings', {'lease_seconds': 15, 'idle_seconds': 5})

    @classmethod
    def tearDownClass(cls):
        for p in cls.procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        cls.srv.close()
        cls.pool.terminate()

    # ---------------------------------------------------------------- helpers

    def worker(self, name, work=None, exe=None, **extra):
        work = work or os.path.join(self.tmp, name)
        log = open(os.path.join(self.tmp, name + '.log'), 'a')
        env = {**os.environ, 'DISPATCH_URL': self.srv.url, 'WORKER_TOKEN': WORKER_TOKEN, 'DFPRP_NAME': 'Test',
               'DFPRP_EXE': exe or self.flaky, 'WORK_DIR': work, 'SELFTEST': 'quick', 'EXTRA_ARGS': '-B 100',
               'CKPT_PART_CHARS': '8000', 'BAD_NODE_SLEEP': '1', 'PYTHONUNBUFFERED': '1', **extra}
        p = subprocess.Popen([sys.executable, '-I', WORKER], env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        log.close()
        p.name, p.work, p.logfile = name, work, log.name
        self.procs.append(p)
        return p

    def log(self, p):
        with open(p.logfile) as f:
            return f.read()

    def exp(self, n):
        st, r, _ = self.srv.admin('GET', f'/admin/exp?n={n}&c=25')
        return r['exp'] if st == 200 else None

    def done(self, n):
        e = self.exp(n)
        return e and e['state'] == 'done'

    def ck_at_least(self, n, it):
        e = self.exp(n)
        return e and e['ck_iter'] >= it

    def events(self, kind=None):
        ev = self.srv.admin('GET', '/admin/events?limit=2000')[1]['events']
        return [e for e in ev if kind is None or e['kind'] == kind]

    def add(self, *ns):
        st, r, _ = self.srv.admin('POST', '/admin/add?c=25', text=' '.join(map(str, ns)))
        self.assertEqual(st, 200, r)

    def stop(self, p, sig=signal.SIGTERM, timeout=60):
        if sig == signal.SIGKILL:
            os.killpg(p.pid, signal.SIGKILL)   # the whole container goes: worker and dfprp
        else:
            os.kill(p.pid, sig)                # docker stop: SIGTERM to the worker (PID 1) only
        return p.wait(timeout)

    # ---------------------------------------------------------------- the scenarios, in order

    def test_1_normal_badgpu_and_failing_exponent(self):
        self.add(*SHORT[:5], FAIL_N)
        bad = self.worker('badgpu', exe=self.badgpu)
        w1, w2 = self.worker('w1'), self.worker('w2')
        self.assertEqual(bad.wait(120), 1)
        self.assertIn('self-test failed', self.log(bad))
        wait(lambda: all(self.done(n) for n in SHORT[:5]) and self.exp(FAIL_N)['state'] == 'error', 600,
             'the short exponents')
        self.assertEqual(self.exp(FAIL_N)['fails'], 3)
        kinds = [e['kind'] for e in self.events()]
        self.assertIn('selftest_failed', kinds)
        self.assertIn('bad_node', kinds)
        self.assertFalse(any('GPU-bad' in (e['worker'] or '') for e in self.events('fail')))
        leased_by = {self.exp(n)['worker'] for n in SHORT[:5] + [FAIL_N]}
        self.assertFalse(any('Broken' in (w or '') or 'GPU-bad' in (w or '') for w in leased_by), 'the bad GPU got work')
        self.assertIsNone(w1.poll())   # one exponent failing 3 times does not make a node "bad"
        self.assertIsNone(w2.poll())
        self.assertEqual(self.stop(w1), 0)
        self.assertEqual(self.stop(w2), 0)

    def test_2_killed_node_another_continues(self):
        n = LONG[0]
        self.add(n)
        a = self.worker('a')
        wait(lambda: self.ck_at_least(n, 20000), 300, 'a checkpoint from a')
        self.stop(a, signal.SIGKILL)
        b = self.worker('b')                    # a new node: empty disk
        wait(lambda: self.done(n), 600, f'n={n} on b')
        self.assertIn(f'n={n}: continuing from the uploaded checkpoint', self.log(b))
        self.assertTrue(any(e['kind'] == 'takeover' and e['n'] == n for e in self.events()))
        self.__class__.b = b

    def test_3_sigterm_hands_back_at_once(self):
        n = LONG[1]
        self.add(n)
        b = self.__class__.b
        wait(lambda: self.ck_at_least(n, 20000), 300, 'a checkpoint from b')
        self.assertEqual(self.stop(b), 0)
        e = self.exp(n)
        self.assertEqual(e['state'], 'todo')    # released, not waiting for the lease to run out
        self.assertIsNone(e['expires_in'])
        self.assertGreaterEqual(e['ck_iter'], 20000)
        t0 = time.time()
        c = self.worker('c')
        wait(lambda: self.exp(n)['state'] == 'leased', 120, 'c to take it')
        self.assertLess(time.time() - t0, 60)
        wait(lambda: self.done(n), 600, f'n={n} on c')
        self.assertIn('continuing from the uploaded checkpoint', self.log(c))
        self.__class__.c = c

    def test_4_damaged_checkpoint(self):
        n = LONG[2]
        self.add(n)
        c = self.__class__.c
        wait(lambda: self.ck_at_least(n, 20000), 300, 'a checkpoint from c')
        self.stop(c, signal.SIGKILL)
        # flip characters in the middle of the stored data (same length, so only the SHA-256 shows it)
        self.srv.sql(f"UPDATE ckpt SET data = substr(data, 1, 100) || 'AAAAAAAA' || substr(data, 109) "
                     f"WHERE n = {n} AND part = 0")
        d = self.worker('d')
        wait(lambda: self.done(n), 600, f'n={n} on d')
        self.assertIn('damaged', self.log(d))
        self.assertTrue(any(e['kind'] == 'fail' and e['n'] == n and 'damaged checkpoint' in e['detail']
                            for e in self.events()))
        self.__class__.d = d

    def test_5_same_node_restart(self):
        n = LONG[3]
        self.add(n)
        d = self.__class__.d
        wait(lambda: self.ck_at_least(n, 20000), 300, 'a checkpoint from d')
        self.stop(d, signal.SIGKILL)
        d2 = self.worker('d', work=d.work)      # same disk
        wait(lambda: self.done(n), 600, f'n={n} on d again')
        self.assertRegex(self.log(d2), rf"n={n}: continuing from (this disk's|the uploaded) checkpoint")
        self.__class__.d = d2

    def test_6_server_down_when_the_result_is_due(self):
        n = SHORT[5]
        self.add(n)
        d = self.__class__.d
        wait(lambda: (self.exp(n) or {}).get('state') == 'leased', 120, 'd to take it')
        self.srv.stop()
        wait(lambda: f'RES64' in open(os.path.join(d.work, 'job', f'dfprp_{n}.log')).read()
             if os.path.exists(os.path.join(d.work, 'job', f'dfprp_{n}.log')) else False, 300, 'the test to end')
        time.sleep(8)
        self.assertEqual(self.stop(d), 0)
        pending = [f for f in os.listdir(os.path.join(d.work, 'pending')) if f.endswith('.json')]
        self.assertEqual(len(pending), 1, 'the result was not kept on disk')
        self.srv.start()
        d2 = self.worker('d', work=d.work)
        wait(lambda: self.done(n), 300, 'the kept result to arrive')
        self.assertEqual(os.listdir(os.path.join(d.work, 'pending')), [])
        self.stop(d2)

    def test_6b_three_slots_under_mps(self):
        calls = os.path.join(self.tmp, 'mps-calls')
        fake = os.path.join(self.tmp, 'fake-mps-control')
        with open(fake, 'w') as f:
            f.write(f'#!/bin/sh\nif [ "$1" = "-d" ]; then echo start >> {calls}; exit 0; fi\nread c; echo "$c" >> {calls}\n')
        os.chmod(fake, 0o755)
        self.add(*SLOT_N)
        w = self.worker('slots', GPU_SLOTS='3', MPS_CONTROL=fake)
        wait(lambda: 'GPU slots:' in self.log(w), 300, 'the slot set-up')
        log = self.log(w)
        self.assertIn('MPS daemon started; 3 at once: RES64 D6077DAFC085AB4C, D6077DAFC085AB4C, D6077DAFC085AB4C OK; '
                      '3 slots', log)
        wait(lambda: all(self.done(n) for n in SLOT_N), 900, 'the slot exponents')
        log = self.log(w)
        for k in range(3):
            self.assertIn(f'[slot {k}] got n=', log)
        # three exponents at the same time at some point
        running, most = set(), 0
        for line in log.splitlines():
            m = re.search(r'\] got n=(\d+)', line)
            if m:
                running.add(m.group(1))
            m = re.search(r'n=(\d+) composite RES64', line)
            if m:
                running.discard(m.group(1))
            most = max(most, len(running))
        self.assertEqual(most, 3)
        leased_by = {self.exp(n)['worker'] for n in SLOT_N}
        self.assertEqual({re.search(r' \| (slot \d) \| ', w).group(1) for w in leased_by}, {'slot 0', 'slot 1', 'slot 2'})
        st, body, h = self.srv.admin('GET', '/admin/results', raw=True)
        rows = [json.loads(x) for x in body.decode().splitlines()]
        self.assertTrue(all(r.get('gpu_slots') == 3 for r in rows if r['n'] in SLOT_N))
        self.assertTrue(all('gpu_slots' not in r for r in rows if r['n'] not in SLOT_N))
        s = self.srv.admin('GET', '/admin/status')[1]
        self.assertTrue(any(g['gpu'].endswith(' x3') for g in s['gpus']), s['gpus'])
        self.assertEqual(self.stop(w), 0)
        self.assertEqual(open(calls).read().split(), ['start', 'quit'])

    def test_7_all_residues_right(self):
        refs = dict(self.refs.get(1800))
        st, body, h = self.srv.admin('GET', '/admin/results', raw=True)
        rows = [json.loads(x) for x in body.decode().splitlines()]
        by = {}
        for r in rows:
            by.setdefault(r['n'], []).append(r)
        self.assertEqual(sorted(by), sorted(LONG + SHORT + SLOT_N))
        for n, rs in by.items():
            for r in rs:
                self.assertEqual(r['res64'], refs[n], f'n={n}')
                self.assertEqual(r['status'], 'C')
                self.assertEqual(r['program'], 'dfprp')
                self.assertEqual(r['c'], -25)
                self.assertTrue(r['user'].startswith('Test'))
                self.assertEqual(r['errors'], {'gerbicz': 0})
                self.assertEqual(len(r['res2048']), 512)
        self.assertEqual(len(rows), len(by), 'duplicate results')
        self.assertEqual(self.events('MISMATCH'), [])
        self.assertEqual(self.srv.sql('SELECT COUNT(*) AS k FROM ckpt')[0]['k'], 0, 'checkpoints left behind')
        s = self.srv.admin('GET', '/admin/status')[1]
        self.assertEqual(s['counts'], {'done': len(by), 'error': 1})
        self.assertEqual(sum(g['tests'] for g in s['gpus']), len(rows))
        print('\nper-GPU summary:', s['gpus'])


if __name__ == '__main__':
    unittest.main()
