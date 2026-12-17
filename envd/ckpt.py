"""Resumable process-pool map: each job's result is pickled to ckdir so a killed run restarts where it stopped."""
import hashlib, os, pickle
from concurrent.futures import as_completed
from pathlib import Path


def _key(job):
    return hashlib.sha1(repr(job).encode()).hexdigest()[:16]


def cmap(ex, fn, jobs, ckdir, log_every=25):
    ck = Path(ckdir); ck.mkdir(parents=True, exist_ok=True); out = {}; todo = []
    for j in jobs:
        f = ck / f"{_key(j)}.pkl"
        if f.exists():
            try: out[_key(j)] = pickle.loads(f.read_bytes()); continue
            except Exception: pass
        todo.append(j)
    print(f"ckpt: {len(jobs) - len(todo)} cached, {len(todo)} to run", flush=True)
    futs = {ex.submit(fn, j): j for j in todo}
    for n, fu in enumerate(as_completed(futs)):
        j = futs[fu]; r = fu.result(); k = _key(j); tmp = ck / f"{k}.tmp"
        tmp.write_bytes(pickle.dumps(r)); os.replace(tmp, ck / f"{k}.pkl"); out[k] = r
        if n % log_every == 0: print(n, len(todo), flush=True)
    return [out[_key(j)] for j in jobs]
