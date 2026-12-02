# End-to-end test of the Prime95 CPU slots next to the GPU worker: the real work server (wrangler dev + local D1),
# real salad_worker.py processes, a real dfprp build (as in test_e2e.py) and a stand-in for mprime (fake_mprime.py,
# same files and output lines; MPRIME_EXE=/path/to/real/mprime runs the real one instead).
#
#   DFPRP_EXE=/path/to/dfprp python -m unittest salad/tests/test_cpu.py -v
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Server, WORKER_TOKEN  # noqa: E402
from test_e2e import ref64, wait  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(os.path.dirname(HERE), 'salad_worker.py')
EXE = os.environ.get('DFPRP_EXE', '')
MPRIME = os.environ.get('MPRIME_EXE') or os.path.join(HERE, 'fake_mprime.py')


@unittest.skipUnless(EXE and os.path.exists(EXE), 'set DFPRP_EXE to a dfprp build')
class CpuSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='dfprp-cpu-')
        cls.srv = Server()
        cls.procs = []
        cls.srv.admin('POST', '/admin/settings', {'lease_seconds': 15, 'idle_seconds': 5, 'cpu_lease_seconds': 24})

    @classmethod
    def tearDownClass(cls):
        for p in cls.procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        subprocess.run(['pkill', '-f', '--', '-W' + cls.tmp])   # mprime processes of these tests only
        cls.srv.close()

    def worker(self, name, **extra):
        work = os.path.join(self.tmp, name)
        log = open(os.path.join(self.tmp, name + '.log'), 'a')
        env = {**os.environ, 'DISPATCH_URL': self.srv.url, 'WORKER_TOKEN': WORKER_TOKEN, 'DFPRP_NAME': 'Test',
               'DFPRP_EXE': EXE, 'WORK_DIR': work, 'SELFTEST': 'quick', 'EXTRA_ARGS': '-B 100',
               'CKPT_PART_CHARS': '8000', 'BAD_NODE_SLEEP': '1', 'PYTHONUNBUFFERED': '1', 'MPRIME_EXE': MPRIME,
               'CPU_WORKERS': '2', 'CPU_UPLOAD_SECONDS': '2', 'FAKE_SAVE_SECONDS': '1', 'IDLE_EXIT_MINUTES': '0',
               **extra}
        p = subprocess.Popen([sys.executable, '-I', WORKER], env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        log.close()
        p.name, p.logfile = name, log.name
        self.procs.append(p)
        return p

    def log(self, p):
        return open(p.logfile).read()

    def exp(self, n):
        st, r, _ = self.srv.admin('GET', f'/admin/exp?n={n}&c=25')
        return r if st == 200 else None

    def done(self, n):
        r = self.exp(n)
        return r and r['exp']['state'] == 'done'

    def add(self, *ns):
        st, r, _ = self.srv.admin('POST', '/admin/add?c=25', text=' '.join(map(str, ns)))
        self.assertEqual(st, 200, r)

    def events(self, kind=None):
        ev = self.srv.admin('GET', '/admin/events?limit=2000')[1]['events']
        return [e for e in ev if kind is None or e['kind'] == kind]

    def check_results(self, ns):
        for n in ns:
            want = ref64(n)[1]
            for res in self.exp(n)['results']:
                self.assertEqual(res['line']['res64'], want, (n, res['line'].get('program')))

    def test_1_gpu_and_cpu_share_the_queue(self):
        small = [30011, 30013, 30047, 40009]
        big = [60013, 60029]                 # CPU slots take the largest n
        self.add(*small, *big)
        p = self.worker('both', FAKE_MS_PER_ITER='0.3')
        wait(lambda: all(self.done(n) for n in small + big), 600, 'all six done')
        lines = {n: self.exp(n)['results'][0]['line'] for n in small + big}
        progs = {n: l['program'] for n, l in lines.items()}
        self.assertIn('Prime95', progs.values(), progs)
        self.assertIn('dfprp', progs.values(), progs)
        cpu = [l for l in lines.values() if l['program'] == 'Prime95']
        for l in cpu:
            self.assertTrue(l['user'].startswith('Test - ') and l['user'].endswith('-CPU'), l['user'])
            self.assertEqual((l['worktype'], l['residue-type']), ('PRP-3', 1))
            self.assertEqual(l['prime95']['program']['name'], 'Prime95')
        self.check_results(small + big)
        text = self.log(p)
        self.assertIn('CPU self-test: mprime n=20011 RES64 D6077DAFC085AB4C OK', text)
        self.assertIn('2 Prime95 slot(s)', text)
        self.assertEqual(self.stop(p), 0)

    def stop(self, p, sig=signal.SIGTERM, timeout=120):
        os.kill(p.pid, sig)
        return p.wait(timeout)

    def test_2_sigterm_then_another_cpu_continues(self):
        n = 70001
        self.add(n)
        p = self.worker('cpu1', GPU='0', CPU_WORKERS='1', FAKE_MS_PER_ITER='2')
        wait(lambda: (self.exp(n)['exp']['ck_iter'] or 0) >= 10000, 300, 'a CPU checkpoint')
        self.assertEqual(self.stop(p), 0)
        e = self.exp(n)['exp']
        self.assertEqual(e['state'], 'todo')            # handed back at once
        q = self.worker('cpu2', GPU='0', CPU_WORKERS='1', FAKE_MS_PER_ITER='0.2')
        wait(lambda: self.done(n), 600, 'the second machine to finish it')
        self.assertIn('continuing from the uploaded Prime95 file', self.log(q))
        self.check_results([n])
        self.stop(q)

    def test_3_gpu_takes_over_at_the_end_then_idle_exit(self):
        n = 80021
        self.add(n)
        c = self.worker('slowcpu', GPU='0', CPU_WORKERS='1', FAKE_MS_PER_ITER='20')
        wait(lambda: self.exp(n)['exp']['state'] == 'leased', 120, 'the CPU to take it')
        time.sleep(3)
        g = self.worker('gpu', CPU_WORKERS='0', IDLE_EXIT_MINUTES='0.3')
        wait(lambda: self.done(n), 600, 'the GPU to finish the CPU test')
        self.assertTrue(any('GPU took over' in (e['detail'] or '') for e in self.events('takeover')))
        self.assertEqual(self.exp(n)['results'][0]['line']['program'], 'dfprp')
        self.check_results([n])
        wait(lambda: 'taken over by another machine' in self.log(c), 120, 'the CPU slot to drop it')
        self.assertEqual(g.wait(180), 0)                 # nothing left: the GPU worker exits by itself
        self.assertIn('no work for', self.log(g))
        self.stop(c)


if __name__ == '__main__':
    unittest.main()
