"""Runs the world and streams it to the browser.  python view/server.py [port] [seed]  ->  http://127.0.0.1:8850"""
import json, os, sys, threading, time, struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from world.sim import World, YEAR, DAY
from world import nature
from world.creatures import *
from world.land import S
from world import ground as GR
from world.matter import STUFF, KIND, LEN, WID, THK, HOLLOW, HOLDER, GROUP, PX, PY

lock = threading.Lock(); W = None; speed = 6.; real = 0.; hist = []; serial = 0; building = False
MODES = ['resting', 'looking for food', 'going to water', 'fleeing', 'hunting', 'courting', 'sleeping', 'staying with others', 'playing']


def new(seed):
    global W, hist, serial, building
    building = True
    w = World(seed)
    with lock:
        W = w; hist = [[0] + w.c.count().tolist()]; serial += 1
    building = False


def loop():
    global real
    debt = 0.; last = time.perf_counter(); mark = last; done = 0
    while True:
        now = time.perf_counter(); debt = min(debt + speed * (now - last), max(4., speed * .25)); last = now; n = int(debt)
        if n < 1 or W is None or building: time.sleep(.004)
        else:
            t0 = time.perf_counter()
            while n > 0 and time.perf_counter() - t0 < .05:
                with lock:
                    W.step(1)
                    if W.t % (YEAR // 8) == 0:
                        hist.append([round(W.t / YEAR, 3)] + W.c.count().tolist()); del hist[:-1600]
                n -= 1; debt -= 1; done += 1
            time.sleep(.001)
        if now - mark > 1: real = done / (now - mark); done = 0; mark = now


def q8(a, hi): return np.clip(a * (255. / hi), 0, 255).astype(np.uint8)


def state(fields):
    with lock:
        w = W; c = w.c; ix = np.flatnonzero(c.alive); A = c.C[ix]
        full = A[:, STORE] / (c.P[ix, FAT] * A[:, MASS])
        rows = np.stack([A[:, ID], A[:, X], A[:, Y], A[:, HD], A[:, LINE], A[:, MASS], A[:, MODE], A[:, AGE] / A[:, MATURE], full, A[:, HEALTH], A[:, SICK], A[:, SEX]], 1).astype(np.float32)
        cl = w.climate
        h = dict(t=w.t, day=DAY, year=YEAR, season=float(cl.season(w.t)), light=cl.light(w.t), warm=cl.warmth(w.t), rain=float(cl.rain), sea=float(cl.sea), storm=bool(cl.storm), wild=bool(cl.wild),
                 count=c.count().tolist(), speed=speed, real=real, fires=int((w.fire > 0).sum()), serial=serial, S=S, n=len(ix), fields=fields, building=building)
        body = rows.tobytes()
        if fields:
            h['hist'] = hist; T = w.hands.T; on = np.flatnonzero(w.hands.on); h['stuff'] = [[int(k), int(T[k, KIND]), *(round(float(T[k, q]), 3) for q in (PX, PY, LEN, WID, THK, HOLLOW)), int(T[k, HOLDER]), int(T[k, GROUP])] for k in on[:4000]]
            h['dug'] = [[int(b), int(a), int(u), int(v), int(z), int(q.mat[u, v, max(0, z - 1)])] for (a, b), q in w.hands.sites.items() for tp in [GR.Z - np.argmax(q.mat[:, :, ::-1] > 0, axis=2)] for u, v in np.argwhere(tp != GR.GROUND) for z in [tp[u, v]]][:6000]; h['bones'] = c.bones[:min(int(c.nb[0]), 4000), :2].round(1).tolist()
            body += b''.join(q8(w.B[k], nature.CAP[k]).tobytes() for k in range(7))
            body += q8(np.maximum(w.fire, 0), 12).tobytes() + q8(np.maximum(-w.fire, 0), 150).tobytes() + (w.fresh * 255).astype(np.uint8).tobytes() + q8(w.wetbase, 1).tobytes()
        j = json.dumps(h).encode()
    j += b' ' * (-len(j) % 4)
    return struct.pack('<I', len(j)) + j + body


def one(uid):
    with lock:
        c = W.c; k = np.flatnonzero(c.alive & (c.C[:, ID] == uid))
        if not len(k): return dict(dead=True)
        i = k[0]; a = c.C[i]; p = c.P[i]
        kids = int((c.alive & (c.C[:, MOMID] == uid)).sum())
        part = lambda g: np.log(p[g] / LO[g]) / np.log(HI[g] / LO[g]) if LOGG[g] else (p[g] - LO[g]) / (HI[g] - LO[g])
        return dict(id=uid, kind=NAMES[int(a[LINE])], sex='female' if a[SEX] == 0 else 'male', age=float(a[AGE]), mature=float(a[MATURE]), mass=float(a[MASS]),
                    full=float(a[STORE] / (p[FAT] * a[MASS])), water=float(a[WATER]), tired=float(a[TIRED]), health=float(a[HEALTH]), sick=bool(a[SICK] > 0),
                    doing=MODES[int(a[MODE])], pregnant=bool(a[PREG] > 0), gen=int(a[GEN]), kids=kids, holding=[STUFF[int(q[KIND])] for q in W.hands.T[W.hands.on & (W.hands.T[:, HOLDER] == uid)]], genes=[[GENES[g], float(part(g))] for g in range(NG)])


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(s, *a): pass

    def out(s, b, ty='application/octet-stream', code=200):
        s.send_response(code); s.send_header('Content-Type', ty); s.send_header('Content-Length', str(len(b)))
        s.send_header('Cache-Control', 'no-store'); s.end_headers(); s.wfile.write(b)

    def do_GET(s):
        u = urlparse(s.path); q = parse_qs(u.query, keep_blank_values=True)
        try:
            if u.path in ('/state', '/land', '/one') and W is None: return s.out(b'{}', 'application/json', 503)
            if u.path == '/state': return s.out(state('f' in q))
            if u.path == '/land': return s.out(W.h.astype(np.float32).tobytes() + W.level.astype(np.float32).tobytes() + ((W.flow > 36) & (W.h > 0)).astype(np.uint8).tobytes() + np.where(W.h > 0, np.clip(W.depth, 0, 12), 0).astype(np.float32).tobytes())
            if u.path == '/one': return s.out(json.dumps(one(int(q['id'][0]))).encode(), 'application/json')
            f = os.path.normpath(os.path.join(HERE, 'index.html' if u.path == '/' else u.path.lstrip('/')))
            if not f.startswith(HERE + os.sep) or not os.path.isfile(f): return s.out(b'not found', 'text/plain', 404)
            ty = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript'}.get(os.path.splitext(f)[1], 'application/octet-stream')
            with open(f, 'rb') as fh: s.out(fh.read(), ty)
        except ConnectionError: pass

    def do_POST(s):
        global speed
        if s.headers.get('X-World') != '1': return s.out(b'no', 'text/plain', 403)      # only our own page may steer
        u = urlparse(s.path); q = parse_qs(u.query)
        if u.path == '/speed': speed = min(1e5, max(0., float(q['x'][0])))
        elif u.path == '/new' and not building: threading.Thread(target=new, args=(int(q['seed'][0]),), daemon=True).start()
        s.out(b'{}', 'application/json')


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8850; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    threading.Thread(target=new, args=(seed,), daemon=True).start(); threading.Thread(target=loop, daemon=True).start()
    print(f'http://127.0.0.1:{port}', flush=True); ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
