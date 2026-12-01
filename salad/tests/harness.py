# Test helpers: a local work server (wrangler dev + local D1, the same workerd runtime Cloudflare uses) and HTTP calls.
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DISPATCH = os.path.join(os.path.dirname(HERE), 'dispatch')
WORKER_TOKEN = 'test-worker-token'
ADMIN_TOKEN = 'test-admin-token'
os.environ['NO_PROXY'] = os.environ['no_proxy'] = 'localhost,127.0.0.1'


def free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Server:
    """wrangler dev on a fresh local D1; stop()/start() keep the data (an outage), close() removes it"""

    def __init__(self):
        self.state = tempfile.mkdtemp(prefix='dfprp-d1-')
        self.port = free_port()
        self.url = f'http://127.0.0.1:{self.port}'
        self.proc = None
        with open(os.path.join(DISPATCH, '.dev.vars'), 'w') as f:
            f.write(f'WORKER_TOKEN={WORKER_TOKEN}\nADMIN_TOKEN={ADMIN_TOKEN}\n')
        self.wrangler('d1', 'execute', 'dfprp-work', '--local', '--persist-to', self.state, '--file', 'schema.sql')
        self.start()

    def wrangler(self, *args):
        r = subprocess.run(['npx', 'wrangler'] + list(args), cwd=DISPATCH, capture_output=True, text=True,
                           env={**os.environ, 'WRANGLER_SEND_METRICS': 'false'}, timeout=180)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        return r.stdout

    def sql(self, command):
        # a second process on the same local SQLite file: retried, as it can collide with wrangler dev's own writes
        for k in range(6):
            try:
                out = self.wrangler('d1', 'execute', 'dfprp-work', '--local', '--persist-to', self.state, '--json',
                                    '--command', command)
                return json.loads(out[out.index('['):])[0]['results']   # wrangler may print a proxy notice first
            except (RuntimeError, ValueError):
                if k == 5:
                    raise
                time.sleep(2)

    def start(self):
        self.log = open(os.path.join(self.state, 'wrangler.log'), 'a')
        self.proc = subprocess.Popen(
            ['npx', 'wrangler', 'dev', '--local', '--persist-to', self.state, '--port', str(self.port),
             '--ip', '127.0.0.1', '--show-interactive-dev-session=false'],
            cwd=DISPATCH, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, 'WRANGLER_SEND_METRICS': 'false'})
        for _ in range(120):
            try:
                if call(self.url, 'GET', '/api/ping')[1].get('ok'):
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError('wrangler dev did not start: ' + open(self.log.name).read()[-3000:])

    def stop(self):
        if self.proc:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc = None

    def close(self):
        self.stop()
        shutil.rmtree(self.state, ignore_errors=True)

    def api(self, method, path, obj=None, **kw):
        return call(self.url, method, path, obj, token=WORKER_TOKEN, **kw)

    def admin(self, method, path, obj=None, **kw):
        return call(self.url, method, path, obj, token=ADMIN_TOKEN, **kw)


def call(base, method, path, obj=None, token=None, data=None, raw=False, text=None):
    body = json.dumps(obj).encode() if obj is not None else (text.encode() if text is not None else data)
    req = urllib.request.Request(base + path, data=body, method=method)
    if token:
        req.add_header('authorization', 'Bearer ' + token)
    if obj is not None:
        req.add_header('content-type', 'application/json')
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            b = r.read()
            return r.status, (b if raw else json.loads(b or b'{}')), dict(r.headers)
    except urllib.error.HTTPError as e:
        b = e.read()
        try:
            return e.code, json.loads(b), dict(e.headers)
        except ValueError:
            return e.code, b, dict(e.headers)
