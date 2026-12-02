#!/usr/bin/env python3
# Command line for the dfprp work server (salad/dispatch). Needs only Python 3.
#
#   set DFPRP_WORK_URL=https://dfprp-work.<account>.workers.dev      (Windows: set; Linux/macOS: export)
#   set DFPRP_ADMIN_TOKEN=<the ADMIN_TOKEN secret>
#
#   python admin.py status                        counts, running tests, minutes per n by GPU model, PRPs, errors
#   python admin.py add exponents.txt             queue exponents (spaces, commas or lines; 2^n - 25)
#   python admin.py remove exponents.txt          take exponents out of the queue (only ones not started)
#   python admin.py results results.json.txt      append the results not fetched yet (the line format of
#                                                 Prime95's results.json.txt / the Kaggle runner)
#   python admin.py pause | resume                stop / restart handing out work (running tests finish)
#   python admin.py set --args "-B 500"           dfprp options for new tests (allowed: -B k, --fp32, --fp64,
#                                                 --fused, -report k; "" clears them)
#   python admin.py exp 4100021                   one exponent: state, checkpoint, results
#   python admin.py requeue 4100021               put an exponent in state "error" back in the queue
#   python admin.py events [--kind bench]         the event log (self-tests, benchmarks, takeovers, failures)
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request


def call(url, token, method, path, obj=None, text=None):
    data = json.dumps(obj).encode() if obj is not None else (text.encode() if text is not None else None)
    req = urllib.request.Request(url.rstrip('/') + path, data=data, method=method)
    req.add_header('authorization', 'Bearer ' + token)
    req.add_header('user-agent', 'dfprp-admin/1.0')
    if obj is not None:
        req.add_header('content-type', 'application/json')
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def need_ok(st, body):
    if st != 200:
        raise SystemExit(f'server answered {st}: {body[:500].decode("utf-8", "replace")}')
    return json.loads(body) if body[:1] in (b'{', b'[') else body


def read_exps(path):
    text = sys.stdin.read() if path == '-' else open(path, encoding='utf-8').read()
    exps = [t for t in re.split(r'[\s,;\[\]]+', text) if t]
    bad = [t for t in exps if not t.isdigit()]
    if bad:
        raise SystemExit(f'{path}: not exponents: {bad[:5]}')
    return ' '.join(exps), len(exps)


def ago(t):
    if t is None:
        return '-'
    return time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(t))


def main():
    ap = argparse.ArgumentParser(description='dfprp work server admin')
    ap.add_argument('--url', default=os.environ.get('DFPRP_WORK_URL'))
    ap.add_argument('--token', default=os.environ.get('DFPRP_ADMIN_TOKEN'))
    ap.add_argument('--c', type=int, default=25)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('status')
    sub.add_parser('add').add_argument('file')
    sub.add_parser('remove').add_argument('file')
    sub.add_parser('results').add_argument('out')
    sub.add_parser('pause')
    sub.add_parser('resume')
    s = sub.add_parser('set')
    s.add_argument('--args', help='dfprp options for new tests, comma separated, e.g. "-B 500"')
    s.add_argument('--lease', type=int, help='seconds a lease lasts without heartbeats (default 600)')
    s.add_argument('--idle', type=int, help='seconds an idle worker waits before asking again (default 600)')
    s.add_argument('--cpu-lease', type=int, help='seconds a Prime95 (CPU) lease lasts without heartbeats (default 1800)')
    s.add_argument('--gpu-takes-cpu', type=int, choices=(0, 1),
                   help='1 (default): an idle GPU takes over the CPU test least far along; 0: never')
    sub.add_parser('exp').add_argument('n', type=int)
    sub.add_parser('requeue').add_argument('n', type=int)
    e = sub.add_parser('events')
    e.add_argument('--kind')
    e.add_argument('--since', type=int, default=0)
    a = ap.parse_args()
    if not a.url or not a.token:
        raise SystemExit('set DFPRP_WORK_URL and DFPRP_ADMIN_TOKEN (or use --url and --token)')
    go = lambda method, path, **kw: call(a.url, a.token, method, path, **kw)

    if a.cmd == 'status':
        s = need_ok(*go('GET', '/admin/status')[:2])
        c = s['counts']
        print(f"queue: {c.get('todo', 0)} waiting, {c.get('leased', 0)} running, {c.get('done', 0)} done, "
              f"{c.get('error', 0)} error;  next n {s['next_todo']};  {s['results']} results stored")
        if s['settings']:
            print('settings:', s['settings'])
        if s['prp']:
            print('\n!!! PROBABLE PRIMES:', ', '.join(f"2^{p['n']}-{p['c']} ({p['worker']})" for p in s['prp']))
        if s['mismatches']:
            print('\nRESIDUE MISMATCHES:')
            for m in s['mismatches']:
                print(f"  n={m['n']}: {m['detail']}")
        if s['gpus']:
            print('\nGPU / CPU model                 tests  min/n  min at 4.1M  Gerbicz errors')
            for g in s['gpus']:
                print(f"  {str(g['gpu'])[:30]:30} {g['tests']:5}  {g['minutes_per_n'] or 0:5}  {g['minutes_at_4_1M'] or 0:11}  "
                      f"{g['gerbicz_errors'] or 0}")
        if s['leased']:
            print('\nrunning:')
            for l in s['leased']:
                print(f"  n={l['n']} {l.get('kind', 'gpu').upper()} iter {l['iter']} (checkpoint {l['ck_iter']}), lease {l['expires_in']} s, "
                      f"{l['leases']} lease(s), {l['worker']}")
        if s['errors']:
            print('\nin state error (failed 3 times; see "events --kind fail", then "requeue N"):',
                  ' '.join(str(x['n']) for x in s['errors']))
        print('\nlast events:')
        for ev in reversed(s['recent_events'][:10]):
            print(f"  {ago(ev['t'])}  {ev['kind']:15} {ev['n'] or '':8} {(ev['detail'] or '')[:90]}")
    elif a.cmd in ('add', 'remove'):
        text, k = read_exps(a.file)
        r = need_ok(*go('POST', f'/admin/{a.cmd}?c={a.c}', text=text)[:2])
        print(f'{k} exponents sent:', r)
    elif a.cmd == 'results':
        mark = a.out + '.lastid'
        since = int(open(mark).read().strip()) if os.path.exists(mark) else 0
        total = 0
        while True:
            st, body, h = go('GET', f'/admin/results?since={since}')
            need_ok(st, body)
            if not body:
                break
            with open(a.out, 'ab') as f:
                f.write(body)
            k = body.count(b'\n')
            total += k
            since = int(h.get('x-last-id') or h.get('X-Last-Id'))
            with open(mark, 'w') as f:
                f.write(str(since))
            if k < 5000:
                break
        print(f'{total} new result lines appended to {a.out} (last id {since})')
    elif a.cmd in ('pause', 'resume'):
        print(need_ok(*go('POST', '/admin/settings', obj={'paused': a.cmd == 'pause'})[:2]))
    elif a.cmd == 'set':
        body = {}
        if a.args is not None:
            body['dfprp_args'] = a.args
        if a.lease is not None:
            body['lease_seconds'] = a.lease
        if a.cpu_lease is not None:
            body['cpu_lease_seconds'] = a.cpu_lease
        if a.gpu_takes_cpu is not None:
            body['gpu_takes_cpu'] = bool(a.gpu_takes_cpu)
        if a.idle is not None:
            body['idle_seconds'] = a.idle
        print(need_ok(*go('POST', '/admin/settings', obj=body)[:2]))
    elif a.cmd == 'exp':
        print(json.dumps(need_ok(*go('GET', f'/admin/exp?n={a.n}&c={a.c}')[:2]), indent=2))
    elif a.cmd == 'requeue':
        print(need_ok(*go('POST', '/admin/requeue', obj={'n': a.n, 'c': a.c})[:2]))
    elif a.cmd == 'events':
        since = a.since
        while True:
            r = need_ok(*go('GET', f'/admin/events?since={since}&limit=2000')[:2])
            for ev in r['events']:
                if not a.kind or ev['kind'] == a.kind:
                    print(f"#{ev['id']} {ago(ev['t'])} {ev['kind']} n={ev['n']} {ev['worker']}\n    "
                          + (ev['detail'] or '').replace('\n', '\n    '))
            if len(r['events']) < 2000:
                break
            since = r['events'][-1]['id']


if __name__ == '__main__':
    main()
