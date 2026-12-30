# Work server tests (no GPU needed):  python -m unittest salad/tests/test_api.py -v
import base64
import gzip
import hashlib
import json
import os
import sys
import threading
import time
import unittest
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import Server, call  # noqa: E402

SRV = None


def setUpModule():
    global SRV
    SRV = Server()


def tearDownModule():
    SRV.close()


def result_line(n, res64='0123456789ABCDEF', status='C', c=25):
    return {'n': n, 'k': 1, 'b': 2, 'c': -c, 'worktype': 'PRP-3', 'residue-type': 1, 'status': status,
            'res64': res64, 'res2048': None, 'program': 'dfprp', 'user': 'Test - GPU-1'}


def fake_ckpt(n, c, it, size):
    head = b''.join(x.to_bytes(8, 'little') for x in (n, c, 1024, it))
    return head + os.urandom(size)


class Api(unittest.TestCase):
    def reset(self, exps, c=25):
        SRV.sql('DELETE FROM exps; DELETE FROM ckpt; DELETE FROM results; DELETE FROM events; DELETE FROM settings;')
        st, r, _ = SRV.admin('POST', f'/admin/add?c={c}', text=' '.join(map(str, exps)))
        self.assertEqual(st, 200, r)
        self.assertEqual(r['added'], len(set(exps)))

    def lease(self, who='w'):
        st, r, _ = SRV.api('POST', '/api/lease', {'worker': who})
        self.assertEqual(st, 200, r)
        return r

    def upload(self, l, blob, part=300000, commit=True, it=None):
        gz = gzip.compress(blob)
        b64 = base64.b64encode(gz)
        gen = uuid.uuid4().hex
        ids = f'n={l["n"]}&c={l["c"]}&lease={l["lease"]}&gen={gen}'
        k = 0
        for k, i in enumerate(range(0, len(b64), part)):
            st, r, _ = SRV.api('PUT', f'/api/ckpt?{ids}&part={k}', data=b64[i:i + part])
            if st != 200:
                return st, r
        if not commit:
            return 200, {'gen': gen, 'gz': gz, 'b64': b64}
        return SRV.api('POST', '/api/ckpt/commit', {
            'n': l['n'], 'c': l['c'], 'lease': l['lease'], 'gen': gen, 'parts': k + 1, 'chars': len(b64),
            'bytes': len(gz), 'sha256': hashlib.sha256(gz).hexdigest(),
            'iter': it if it is not None else int.from_bytes(blob[24:32], 'little')})[:2]

    def download(self, l):
        ck = l['ckpt']
        text = b''
        for k in range(ck['parts']):
            st, b, _ = SRV.api('GET', f'/api/ckpt?n={l["n"]}&c={l["c"]}&lease={l["lease"]}&part={k}', raw=True)
            self.assertEqual(st, 200)
            text += b
        self.assertEqual(len(text), ck['chars'])
        gz = base64.b64decode(text)
        self.assertEqual(len(gz), ck['bytes'])
        self.assertEqual(hashlib.sha256(gz).hexdigest(), ck['sha256'])
        return gzip.decompress(gz)

    # ------------------------------------------------------------------

    def test_auth(self):
        self.reset([4000037])
        for path, method in [('/api/lease', 'POST'), ('/api/heartbeat', 'POST'), ('/api/result', 'POST'),
                             ('/api/ckpt', 'GET'), ('/api/report', 'POST')]:
            for tok in (None, 'wrong', 'test-admin-token'):
                st, r, _ = call(SRV.url, method, path, {}, token=tok)
                self.assertEqual(st, 401, (path, tok, r))
        for path in ('/admin/status', '/admin/results', '/admin/events'):
            for tok in (None, 'test-worker-token'):
                st, r, _ = call(SRV.url, 'GET', path, token=tok)
                self.assertEqual(st, 401, (path, tok))
        st, r, _ = call(SRV.url, 'POST', '/admin/add', text='5000011', token='test-worker-token')
        self.assertEqual(st, 401)

    def test_add_remove_and_order(self):
        self.reset([4000099, 4000037, 4000051])
        st, r, _ = SRV.admin('POST', '/admin/add?c=25', text='4000037,4000061\n4000037')
        self.assertEqual((r['added'], r['already']), (1, 1))
        st, r, _ = SRV.admin('POST', '/admin/add?c=25', text='4000037 abc')
        self.assertEqual(st, 400)
        st, r, _ = SRV.admin('POST', '/admin/add?c=25', text='12')
        self.assertEqual(st, 400)
        got = [self.lease()['n'] for _ in range(2)]
        self.assertEqual(got, [4000099, 4000037])        # original insertion order, then the newly added item
        st, r, _ = SRV.admin('POST', '/admin/remove?c=25', text='4000051 4000061 4000099')
        self.assertEqual(r['removed'], 2)                  # the leased one stays
        self.assertEqual(self.lease()['reason'], 'no work')

    def test_no_double_lease_under_load(self):
        exps = [4000000 + 2 * i + 1 for i in range(30)]
        self.reset(exps)
        got, lock = [], threading.Lock()

        def grab():
            for _ in range(6):
                st, r, _ = SRV.api('POST', '/api/lease', {'worker': threading.current_thread().name})
                if r.get('n'):
                    with lock:
                        got.append(r['n'])
        ts = [threading.Thread(target=grab) for _ in range(12)]   # 72 requests for 30 exponents
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(got), len(set(got)), 'an exponent was leased twice')
        self.assertEqual(sorted(got), exps)                # and every one was handed out

    def test_checkpoint_roundtrip_multipart_and_takeover(self):
        self.reset([4100021], c=25)
        SRV.admin('POST', '/admin/settings', {'lease_seconds': 10})
        a = self.lease('A')
        self.assertIsNone(a['ckpt'])
        self.assertLessEqual(a['heartbeat_seconds'], 3)
        blob = fake_ckpt(4100021, 25, 1000000, 2_600_000)  # random bytes: gzip does not shrink them; 12 parts
        st, r = self.upload(a, blob)
        self.assertEqual(st, 200, r)
        # an older checkpoint must not replace a newer one
        st, r = self.upload(a, fake_ckpt(4100021, 25, 500000, 1000))
        self.assertEqual(st, 409)
        self.assertIn('later checkpoint', r['error'])
        # the lease is still held: nobody else gets it
        self.assertEqual(self.lease('B').get('reason'), 'no work')
        time.sleep(11)                                     # A disappears without notice; its lease runs out
        b = self.lease('B')
        self.assertEqual(b['n'], 4100021)
        self.assertEqual(b['ckpt']['iter'], 1000000)
        self.assertEqual(self.download(b), blob)
        # A comes back: heartbeat, upload and commit are refused
        st, r, _ = SRV.api('POST', '/api/heartbeat', {'n': 4100021, 'c': 25, 'lease': a['lease'], 'iter': 5})
        self.assertTrue(r['lost'])
        st, r = self.upload(a, fake_ckpt(4100021, 25, 2000000, 1000))
        self.assertEqual(st, 409)
        st, r, _ = SRV.api('GET', f'/api/ckpt?n=4100021&c=25&lease={a["lease"]}&part=0', raw=True)
        self.assertEqual(st, 404)
        ev = SRV.admin('GET', '/admin/events')[1]['events']
        self.assertTrue(any(e['kind'] == 'takeover' and e['n'] == 4100021 for e in ev))
        # only the current checkpoint's rows remain
        rows = SRV.sql('SELECT COUNT(DISTINCT gen) AS g FROM ckpt')
        self.assertEqual(rows[0]['g'], 1)

    def test_incomplete_commit_refused(self):
        self.reset([4100029])
        a = self.lease()
        blob = fake_ckpt(4100029, 25, 1000000, 900_000)
        st, r = self.upload(a, blob, part=300000, commit=False)
        gen, gz, b64 = r['gen'], r['gz'], r['b64']
        parts = (len(b64) + 299999) // 300000
        for bad in ({'parts': parts + 1}, {'chars': len(b64) + 4}, {'parts': parts - 1}):
            body = {'n': 4100029, 'c': 25, 'lease': a['lease'], 'gen': gen, 'parts': parts, 'chars': len(b64),
                    'bytes': len(gz), 'sha256': hashlib.sha256(gz).hexdigest(), 'iter': 1000000, **bad}
            st, r, _ = SRV.api('POST', '/api/ckpt/commit', body)
            self.assertEqual(st, 409, (bad, r))
        st, r, _ = SRV.api('PUT', f'/api/ckpt?n=4100029&c=25&lease={a["lease"]}&gen={gen}&part=0', data=b'x' * 1000001)
        self.assertEqual(st, 413)
        # and the complete one is accepted
        body = {'n': 4100029, 'c': 25, 'lease': a['lease'], 'gen': gen, 'parts': parts, 'chars': len(b64),
                'bytes': len(gz), 'sha256': hashlib.sha256(gz).hexdigest(), 'iter': 1000000}
        st, r, _ = SRV.api('POST', '/api/ckpt/commit', body)
        self.assertEqual(st, 200, r)

    def test_heartbeat_keeps_lease(self):
        self.reset([4100039])
        SRV.admin('POST', '/admin/settings', {'lease_seconds': 10})
        a = self.lease('A')
        for _ in range(4):
            time.sleep(4)
            st, r, _ = SRV.api('POST', '/api/heartbeat', {'n': 4100039, 'c': 25, 'lease': a['lease'], 'iter': 7})
            self.assertTrue(r['ok'])
        self.assertEqual(self.lease('B').get('reason'), 'no work')   # 16 s > 10 s, but heartbeats kept it

    def test_results_kept_duplicates_and_mismatch(self):
        self.reset([4100051, 4100053])
        a = self.lease('A')
        st, r, _ = SRV.api('POST', '/api/result', {'n': 4100051, 'c': 25, 'lease': a['lease'], 'worker': 'A',
                                                   'result': result_line(4100051, 'AAAAAAAAAAAAAAAA')})
        self.assertEqual(st, 200, r)
        self.assertFalse(r['duplicate'])
        b = self.lease('B')
        self.assertEqual(b['n'], 4100053)                  # a finished n is never handed out again
        # a late duplicate from a stale lease is still stored, and a different residue is flagged
        st, r, _ = SRV.api('POST', '/api/result', {'n': 4100051, 'c': 25, 'lease': a['lease'], 'worker': 'A2',
                                                   'result': result_line(4100051, 'BBBBBBBBBBBBBBBB')})
        self.assertTrue(r['mismatch'])
        st, body, h = SRV.admin('GET', '/admin/results', raw=True)
        lines = [json.loads(x) for x in body.decode().splitlines()]
        self.assertEqual([x['res64'] for x in lines], ['AAAAAAAAAAAAAAAA', 'BBBBBBBBBBBBBBBB'])
        st, body, h = SRV.admin('GET', f'/admin/results?since={h["x-last-id"]}', raw=True)
        self.assertEqual(body, b'')
        s = SRV.admin('GET', '/admin/status')[1]
        self.assertEqual(s['counts'].get('done'), 1)
        self.assertEqual(len(s['mismatches']), 1)

    def test_result_validation(self):
        self.reset([4100057])
        a = self.lease()
        bad = [dict(result_line(4100057), res64='xyz'), dict(result_line(4100057), n=4100059),
               dict(result_line(4100057), c=-5), dict(result_line(4100057), status='X'),
               dict(result_line(4100057), worktype='PRP-5'), 'text']
        for r in bad:
            st, ans, _ = SRV.api('POST', '/api/result', {'n': 4100057, 'c': 25, 'lease': a['lease'], 'result': r})
            self.assertEqual(st, 400, (r, ans))
        st, ans, _ = SRV.api('POST', '/api/result', {'n': 4100061, 'c': 25, 'result': result_line(4100061)})
        self.assertEqual(st, 404)                          # not on the server
        self.assertEqual(SRV.sql('SELECT COUNT(*) AS k FROM results')[0]['k'], 0)

    def test_prp_event(self):
        self.reset([4100063])
        a = self.lease()
        SRV.api('POST', '/api/result', {'n': 4100063, 'c': 25, 'lease': a['lease'],
                                        'result': result_line(4100063, status='P')})
        s = SRV.admin('GET', '/admin/status')[1]
        self.assertEqual([p['n'] for p in s['prp']], [4100063])

    def test_fail_counts_and_requeue(self):
        self.reset([4100069])
        for k in range(3):
            a = self.lease()
            self.assertEqual(a['n'], 4100069)
            st, r, _ = SRV.api('POST', '/api/fail', {'n': 4100069, 'c': 25, 'lease': a['lease'], 'reason': 'boom'})
            self.assertEqual(r['fails'], k + 1)
        self.assertEqual(r['state'], 'error')
        self.assertEqual(self.lease().get('reason'), 'no work')
        st, r, _ = SRV.admin('POST', '/admin/requeue', {'n': 4100069, 'c': 25})
        self.assertTrue(r['ok'])
        self.assertEqual(self.lease()['n'], 4100069)

    def test_bad_checkpoint_dropped(self):
        self.reset([4100081])
        a = self.lease()
        self.upload(a, fake_ckpt(4100081, 25, 1000000, 5000))
        SRV.api('POST', '/api/fail', {'n': 4100081, 'c': 25, 'lease': a['lease'], 'reason': 'damaged', 'bad_ckpt': True})
        b = self.lease()
        self.assertIsNone(b['ckpt'])

    def test_release_and_pause(self):
        self.reset([4100093])
        a = self.lease()
        st, r, _ = SRV.api('POST', '/api/release', {'n': 4100093, 'c': 25, 'lease': a['lease']})
        self.assertTrue(r['ok'])
        SRV.admin('POST', '/admin/settings', {'paused': True})
        self.assertEqual(self.lease()['reason'], 'paused')
        SRV.admin('POST', '/admin/settings', {'paused': False})
        self.assertEqual(self.lease()['n'], 4100093)       # released: available at once

    def test_settings_args_whitelist(self):
        self.reset([4100099])
        st, r, _ = SRV.admin('POST', '/admin/settings', {'dfprp_args': '-B 500, --fp32'})
        self.assertEqual(st, 200)
        self.assertEqual(self.lease()['args'], ['-B 500', '--fp32'])
        for bad in ('-fresh', '-B 5; rm -rf /', '-L 20', '-dev 1'):
            st, r, _ = SRV.admin('POST', '/admin/settings', {'dfprp_args': bad})
            self.assertEqual(st, 400, bad)

    def test_admin_cli(self):
        import subprocess
        import tempfile
        self.reset([4200001])
        d = tempfile.mkdtemp()
        env = {**os.environ, 'DFPRP_WORK_URL': SRV.url, 'DFPRP_ADMIN_TOKEN': 'test-admin-token'}
        cli = [sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'admin.py')]
        run = lambda *a: subprocess.run(cli + list(a), env=env, capture_output=True, text=True, timeout=60)
        with open(os.path.join(d, 'e.txt'), 'w') as f:
            f.write('4200007\n4200011, 4200013\n')
        r = run('add', os.path.join(d, 'e.txt'))
        self.assertIn("'added': 3", r.stdout, r.stderr)
        r = run('remove', os.path.join(d, 'e.txt'))
        self.assertIn("'removed': 3", r.stdout, r.stderr)
        a = self.lease()
        SRV.api('POST', '/api/result', {'n': a['n'], 'c': 25, 'lease': a['lease'], 'result': result_line(a['n'])})
        out = os.path.join(d, 'results.json.txt')
        r = run('results', out)
        self.assertIn('1 new result lines', r.stdout, r.stderr)
        r = run('results', out)
        self.assertIn('0 new result lines', r.stdout, r.stderr)   # only the new ones are appended
        self.assertEqual(json.loads(open(out).read())['n'], 4200001)
        r = run('status')
        self.assertIn('1 done', r.stdout, r.stderr)
        r = run('set', '--args', '-B 500')
        self.assertIn('-B 500', r.stdout, r.stderr)
        r = run('set', '--args', '-fresh')
        self.assertNotEqual(r.returncode, 0)
        r = run('pause')
        self.assertEqual(self.lease()['reason'], 'paused')
        run('resume')
        r = run('exp', '4200001')
        self.assertIn('"state": "done"', r.stdout, r.stderr)
        r = run('events')
        self.assertIn('admin_add', r.stdout)
        r = subprocess.run(cli + ['status'], env={**env, 'DFPRP_ADMIN_TOKEN': 'wrong'}, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)

    def test_report_kinds(self):
        st, r, _ = SRV.api('POST', '/api/report', {'worker': 'x', 'kind': 'bench', 'detail': 'device: T4'})
        self.assertEqual(st, 200)
        st, r, _ = SRV.api('POST', '/api/report', {'worker': 'x', 'kind': 'DROP TABLE', 'detail': ''})
        self.assertEqual(st, 400)


if __name__ == '__main__':
    unittest.main()
