"""
Optimise points and sweep parameters, with every result cached in a ResultStore.

    store = ResultStore()
    row = run_point(store, dict(C=105, eta=0.99))            # one point
    df = sweep(store, base, {"C": [20, 50, 100], "eta": [0.9, 0.99]})

Points already in the store are never recomputed (see store.py for what
identifies a point). Interrupting a sweep keeps everything computed so far.
"""
import itertools
import os
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

from .model import best, optimize, fidelity, wigner_heralded, ideal_fidelity, coherent_baseline
from .store import MODEL_VERSION, POINT_COLS, canonical, model_inputs, point_key


# --------------------------------------------------------------------------
# one point
# --------------------------------------------------------------------------
def compute_point(params, method="global", x0=None, best_kw=None, progress=None, stop=None):
    """Optimise one point and evaluate every figure of merit (no caching).

    method 'global': best() (differential evolution over the detunings + local polish)
           'local' : optimize() from x0 = (alpha, r_out, dc, om_p, phi)
    best_kw          extra keyword arguments for best() (popsize, maxiter, n_local,
                     workers, ...)
    progress(i, n), stop()   optional callbacks; a stop raises OptimisationCancelled
    Returns a dict with the store.RESULT_COLS entries."""
    p = canonical(params)
    P, C, ds = model_inputs(p)
    fit_r, amax = p["fit_r"], p["alpha_max"]
    t0 = time.time()
    on_bound = ""
    if method == "global" or x0 is None:
        F, x, info = best(C, ds, P, fit_r=fit_r, alpha_max=amax, progress=progress, stop=stop,
                          **(best_kw or {}))
        nfev, on_bound, method = info["nfev"], ";".join(info["on_bound"]), "global"
    else:
        x0 = np.array(x0, float)
        if not fit_r:
            x0[1] = 0.0
        x0[0] = min(max(x0[0], 0.0), amax)
        r = optimize(C, ds, P, x0, n_starts=3, fit_r=fit_r, alpha_max=amax,
                     progress=progress, stop=stop)
        F, x, nfev, method = 1 - r.fun, r.x, r.nfev, "local"
    x = np.array(x, float)
    x[4] %= 2 * np.pi
    F, info = fidelity(x, C, ds, P, return_details=True)
    wh = wigner_heralded(x, C, ds, P, np.zeros(1))          # exact P(m), F_m, nbar_m
    F_id, a_id, r_id = ideal_fidelity(P.eta, C, P.beta, P.r_in, fit_r=fit_r, alpha_max=amax)
    return dict(F=float(F), F_plus=wh[+1][2], F_minus=wh[-1][2], P_plus=wh[+1][1],
                P_minus=wh[-1][1], nbar_plus=wh[+1][3], nbar_minus=wh[-1][3],
                alpha=x[0], r_out=x[1], dc=x[2], om_p=x[3], phi=x[4], chi=float(info["chi"]),
                coherence=float(info["coherence_|O|"]), F_ideal=float(F_id),
                alpha_ideal=float(a_id), r_ideal=float(r_id),
                F_base=float(coherent_baseline(P.beta, x[1])), on_bound=on_bound,
                method=method, nfev=int(nfev), runtime_s=round(time.time() - t0, 3),
                timestamp=pd.Timestamp.now().isoformat(timespec="seconds"),
                model_version=MODEL_VERSION)


def run_point(store, params, method="global", x0=None, force=False, best_kw=None,
              progress=None, stop=None):
    """Cached compute_point(): return the stored row for `params` if there is
    one, otherwise compute it, store it and return the new row.
    force=True recomputes anyway; the stored row is only replaced if the new
    fidelity is higher. Returns a pandas Series (one row of store.df)."""
    if not force:
        row = store.get(params)
        if row is not None:
            return row
    r = compute_point(params, method, x0, best_kw, progress, stop)
    store.put(params, r)
    return store.get(params)


def point_vector(row):
    """The optimised p = (alpha, r_out, dc, om_p, phi) of a stored row."""
    return row[POINT_COLS].to_numpy(float)


def _worker(args):
    params, method, x0, best_kw = args
    return compute_point(params, method, x0, best_kw)


_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@contextmanager
def _single_threaded_blas_children():
    """Workers started inside this block use single-threaded BLAS (they inherit
    the environment when they are spawned, which happens lazily on submit). The
    model's linear algebra is tiny, and n_jobs workers that each start one BLAS
    thread per core waste enough memory to crash workers on a busy machine."""
    old = {k: os.environ.get(k) for k in _THREAD_VARS}
    os.environ.update({k: "1" for k in _THREAD_VARS})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------
# sweeps
# --------------------------------------------------------------------------
def grid_points(base, grid, snake=True):
    """Cartesian product of the grid values on top of base, in 'snake' order
    (each step changes one parameter by one grid step: good for warm starts)."""
    names = list(grid)
    if not names:
        return [dict(base)]
    values = [list(np.atleast_1d(grid[n])) for n in names]
    if snake:
        idx = _snake(values)
    else:
        idx = list(itertools.product(*[range(len(v)) for v in values]))
    return [dict(base, **{n: values[a][i] for a, (n, i) in enumerate(zip(names, ii))})
            for ii in idx]


def _snake(values):
    if len(values) == 1:
        return [(i,) for i in range(len(values[0]))]
    inner = _snake(values[1:])
    out = []
    for i in range(len(values[0])):
        out += [(i,) + t for t in (inner if i % 2 == 0 else inner[::-1])]
    return out


class _Progress:
    """tqdm bar if installed; otherwise one self-updating line (a display
    handle in Jupyter, a carriage-return line in a terminal)."""

    def __init__(self, n, label):
        self.n, self.i, self.t0, self.label = n, 0, time.time(), label
        self.bar = self.handle = None
        try:
            from tqdm.auto import tqdm
            self.bar = tqdm(total=n, desc=label)
            return
        except ImportError:
            pass
        try:
            from IPython import get_ipython
            from IPython.display import display
            ip = get_ipython()
            if ip is not None and "IPKernelApp" in ip.config:
                self.handle = display(self._text(""), display_id=True)
        except ImportError:
            pass

    def _text(self, msg):
        from IPython.display import Pretty
        el = time.time() - self.t0
        left = el / self.i * (self.n - self.i) if self.i else float("nan")
        return Pretty(f"{self.label}: {self.i}/{self.n}  {msg}  "
                      f"[{el:.0f} s elapsed, ~{left:.0f} s left]")

    def step(self, msg=""):
        self.i += 1
        if self.bar is not None:
            self.bar.update(1)
            self.bar.set_postfix_str(msg)
        elif self.handle is not None:
            self.handle.update(self._text(msg))
        else:
            el = time.time() - self.t0
            left = el / self.i * (self.n - self.i)
            print(f"\r{self.label}: {self.i}/{self.n}  {msg}  "
                  f"[{el:.0f} s elapsed, ~{left:.0f} s left]   ", end="", flush=True)

    def close(self):
        if self.bar is not None:
            self.bar.close()
        elif self.handle is None and self.n:
            print()


def sweep(store, base, grid, method="global", n_jobs=1, improve=False, best_kw=None,
          global_every=None, verbose=True):
    """Compute all points of the grid that are not yet in the store and return
    the rows for the whole grid (cached and new) as a DataFrame, in grid order.

    base     dict of fixed parameters (anything not given uses store.DEFAULTS)
    grid     dict {parameter: list of values}; the Cartesian product is swept
    method   'global': best() at every point (robust; parallel with n_jobs > 1)
             'warm'  : best() at the first point, then a local refinement from
                       the optimum of the previous point (snake order). Much
                       faster for fine grids, but can follow a local branch;
                       global_every=k runs best() at every k-th point.
    improve  also re-optimise points already in the store; a result only
             replaces the stored one if its fidelity is higher
    best_kw  extra keyword arguments for best() (popsize, maxiter, n_local, ...)

    Interrupting (Ctrl-C / the stop button) keeps everything computed so far."""
    pts = grid_points(base, grid, snake=(method == "warm"))
    todo = [q for q in pts if improve or store.get(q) is None]
    if verbose:
        print(f"{len(pts)} points, {len(pts) - len(todo)} cached, {len(todo)} to compute "
              f"(method={method}, n_jobs={n_jobs})")
    names = list(grid)
    label = lambda q: ", ".join(f"{n}={q[n]:.4g}" if not isinstance(q[n], str) else f"{n}={q[n]}"
                                for n in names)
    prog = _Progress(len(todo), "sweep") if (verbose and todo) else None
    try:
        if method == "global" and n_jobs > 1 and todo:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with _single_threaded_blas_children():
                ex = ProcessPoolExecutor(min(n_jobs, len(todo)))
                try:
                    futs = {ex.submit(_worker, (q, "global", None, best_kw)): q for q in todo}
                    for f in as_completed(futs):
                        q = futs[f]
                        r = f.result()
                        store.put(q, r)
                        if prog:
                            prog.step(f"{label(q)}: F={r['F']:.4f}")
                except BaseException:
                    ex.shutdown(wait=False, cancel_futures=True)
                    raise
                ex.shutdown()
        else:
            prev_x = None
            todo_keys = {point_key(q) for q in todo}
            for i, q in enumerate(pts):
                if point_key(q) not in todo_keys:
                    prev_x = point_vector(store.get(q))
                    continue
                use_global = (method == "global" or prev_x is None
                              or (global_every and i % global_every == 0))
                r = compute_point(q, "global" if use_global else "local", prev_x, best_kw)
                store.put(q, r)
                kept = store.get(q)
                prev_x = point_vector(kept)
                if prog:
                    prog.step(f"{label(q)}: F={kept['F']:.4f}")
    except KeyboardInterrupt:
        if verbose:
            print("\ninterrupted - results so far are saved")
    finally:
        if prog:
            prog.close()
    keys = [point_key(q) for q in grid_points(base, grid, snake=False)]
    store.refresh()
    return store.df.loc[[k for k in keys if k in store.df.index]].copy()
