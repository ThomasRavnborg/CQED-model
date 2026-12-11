"""
Shared, persistent table of optimised operating points.

    store = ResultStore()                 # results/results_v2.csv in the repo root
    store.get(params)                     # stored row for these inputs, or None
    store.put(params, result)             # add a result (kept only if F improves)
    store.select(eta=0.99, ds=2)          # rows matching some parameter values
    store.current                         # all rows of the current model version

The notebook and the GUI both use the same file, so a point optimised in one is
available in the other and is never computed twice.

What identifies a point
-----------------------
A point's key is a hash of every input that changes the optimum:

  * every SiVParams field, plus C and ds;
  * the optimiser constraints alpha_max and fit_r;
  * MODEL_VERSION, a hash of cqed_cat/modelv2.py.

Editing modelv2.py therefore changes MODEL_VERSION. Old rows stay in the file but
are no longer matched (see ResultStore.versions). Plotting, GUI and sweep code
are not part of the hash, so editing them never invalidates results.

The search settings of best() (popsize, maxiter, n_local, ...) are *not* part of the
key: a row is "the best optimum found so far for these inputs". A new result
for an existing key replaces the stored one only if its fidelity is higher.

Sharing between processes
-------------------------
The CSV file is the single source of truth. Every put() is written to disk
immediately: it takes a short-lived lock file, re-reads the CSV, adds the row
(keeping the higher F per key) and atomically replaces the file. A notebook and
a GUI can therefore run at the same time without overwriting each other's
results. Before every lookup the store checks the file's modification time and
reloads it if another process has written to it.

Parameter dicts
---------------
Any SiVParams field can be given, plus
    C, ds        cooperativity and spin splitting (same units as kappa)
    alpha_max    largest accepted input amplitude alpha (default 10.0)
    fit_r        optimise the target squeezing; "auto" (default) = r_in != 0
    rot_err      shorthand for rot_err1 = rot_err2
    eps_ro       shorthand for eps_ro_up = eps_ro_down
Anything not given takes its value from DEFAULTS. The target cat amplitude
beta is a SiVParams field (an input); the input amplitude alpha is optimised.

The v2 schema (alpha optimised, beta fixed) differs from the v1 schema, so v2
results live in their own file, results/results_v2.csv.
"""
import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pandas as pd

from . import modelv2 as model
from .model import SiVParams

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = REPO_ROOT / "results" / "results_v2.csv"


def _model_version():
    with open(model.__file__, "rb") as f:
        src = f.read().replace(b"\r\n", b"\n")      # robust to Windows line endings
    return hashlib.sha1(src).hexdigest()[:10]


MODEL_VERSION = _model_version()

# Default inputs (shared by notebook, sweeps and GUI): no SiV, photonic or spin errors.
DEFAULTS = dict(asdict(SiVParams(eta=0.99, beta=1.5)), C=105.0, ds=2.0, alpha_max=10.0,
                fit_r="auto")
DEFAULTS["r_bg"] = 0.0
ALIASES = {"rot_err": ("rot_err1", "rot_err2"), "eps_ro": ("eps_ro_up", "eps_ro_down")}

POINT_COLS = ["alpha", "r_out", "dc", "om_p", "phi"]         # the optimised vector p
PARAM_COLS = [f.name for f in fields(SiVParams)] + ["C", "ds", "alpha_max", "fit_r"]
RESULT_COLS = ["F", "F_plus", "F_minus", "P_plus", "P_minus", "nbar_plus", "nbar_minus",
               *POINT_COLS, "chi", "coherence", "F_ideal", "alpha_ideal", "r_ideal", "F_base",
               "on_bound", "method", "nfev", "runtime_s", "timestamp", "model_version"]
COLUMNS = PARAM_COLS + RESULT_COLS
_STR_COLS = {"dephasing_whichpath", "on_bound", "method", "timestamp", "model_version"}
_INT_COLS = {"n_quad", "n_tau", "nfev"}


# --------------------------------------------------------------------------
# parameters and keys
# --------------------------------------------------------------------------
def _num(x):
    """Canonical float: 12 significant digits (removes np.linspace noise)."""
    return float(f"{float(np.real(x)):.12g}")


def canonical(params):
    """Complete, canonical parameter dict: defaults filled in, aliases expanded,
    floats rounded to 12 significant digits, fit_r resolved to a bool."""
    p = dict(DEFAULTS)
    for k, v in params.items():
        if k in ALIASES:
            for kk in ALIASES[k]:
                p[kk] = v
        elif k in p:
            p[k] = v
        else:
            raise KeyError(f"unknown parameter '{k}'")
    for k, v in p.items():
        if k in ("dephasing_whichpath", "fit_r"):
            continue
        if k in ("n_quad", "n_tau"):
            p[k] = int(v)
        elif k == "r_bg" and np.iscomplexobj(v) and np.imag(v) != 0:
            raise ValueError("complex r_bg is not supported by the result store")
        else:
            p[k] = _num(v)
    if p["fit_r"] == "auto":
        p["fit_r"] = bool(p["r_in"] != 0)
    p["fit_r"] = bool(p["fit_r"])
    return p


def point_key(params):
    """16-character hash identifying a parameter set (for the current model)."""
    p = canonical(params)
    s = json.dumps({k: p[k] for k in sorted(p)}, sort_keys=True) + MODEL_VERSION
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def model_inputs(params):
    """(SiVParams, C, ds) for a parameter dict."""
    p = canonical(params)
    P = SiVParams(**{f.name: p[f.name] for f in fields(SiVParams)})
    return P, p["C"], p["ds"]


# --------------------------------------------------------------------------
# table helpers
# --------------------------------------------------------------------------
def _empty():
    return pd.DataFrame(columns=COLUMNS, index=pd.Index([], name="key"))


def _clean(df):
    """Consistent columns and dtypes (CSV round trips lose them)."""
    df = df.reindex(columns=COLUMNS)
    df.index.name = "key"
    for c in COLUMNS:
        if c in _STR_COLS:
            df[c] = df[c].astype(object).where(df[c].notna(), "").astype(str)
        elif c == "fit_r":
            df[c] = df[c].astype(str).str.lower().eq("true")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            if c in _INT_COLS and df[c].notna().all():
                df[c] = df[c].astype(int)
    return df


def _merge(a, b):
    """Union of two tables; for a key present in both, keep the higher F."""
    if len(a) == 0:
        return b.copy()
    if len(b) == 0:
        return a.copy()
    df = pd.concat([a, b])
    df = df.sort_values("F", ascending=False, kind="stable")
    df = df[~df.index.duplicated(keep="first")]
    return _clean(df.sort_values("timestamp", kind="stable"))


# --------------------------------------------------------------------------
# result store
# --------------------------------------------------------------------------
class ResultStore:
    """All computed points in one DataFrame (index = key), saved as CSV.

    store.df              the full table (all model versions)
    store.current         only rows of the current MODEL_VERSION
    store.get(params)     the stored row for a parameter dict, or None
    store.select(C=105)   current rows matching the given parameter values
    store.versions()      number of rows per model version
    store.drop(...)       delete matching rows (they will be recomputed)"""

    def __init__(self, path=DEFAULT_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()       # the GUI uses the store from two threads
        self._mtime = None
        self.df = _empty()
        self.refresh()

    def __len__(self):
        return len(self.df)

    def __repr__(self):
        return (f"ResultStore('{self.path}'): {len(self.current)} points for model "
                f"{MODEL_VERSION}, {len(self.df)} in total")

    # ------------------------------------------------------------ reading
    def _load(self):
        if not self.path.exists():
            return _empty()
        return _clean(pd.read_csv(self.path, index_col="key"))

    def refresh(self):
        """Reload the file if another process (or store) has written to it.
        The file is the single source of truth: every write goes to disk at once."""
        try:
            mtime = os.stat(self.path).st_mtime_ns
        except FileNotFoundError:
            return
        if mtime == self._mtime:
            return
        with self._lock:
            self.df = self._load()
            self._mtime = mtime

    @property
    def current(self):
        self.refresh()
        return self.df[self.df["model_version"] == MODEL_VERSION]

    def versions(self):
        self.refresh()
        return self.df["model_version"].value_counts()

    def get(self, params):
        """Stored row (a pandas Series) for these inputs, or None."""
        k = point_key(params)
        self.refresh()
        with self._lock:
            return self.df.loc[k].copy() if k in self.df.index else None

    def select(self, all_versions=False, rtol=1e-9, **values):
        """Rows whose parameters equal the given values, e.g.
        store.select(eta=0.99, ds=2). Floats are compared with relative
        tolerance rtol; use e.g. rtol=1e-4 to match values typed from a
        rounded table (C=15.07 for 15.0663...)."""
        df = self.df if all_versions else self.current
        mask = np.ones(len(df), bool)
        for k, v in values.items():
            for kk in ALIASES.get(k, (k,)):
                col = df[kk]
                if isinstance(v, (str, bool, np.bool_)):
                    mask &= (col == v).to_numpy()
                else:
                    mask &= np.isclose(col.astype(float), _num(v), rtol=rtol, atol=0)
        return df[mask]

    # ------------------------------------------------------------ writing
    def put(self, params, result):
        """Insert a result and write it to disk. An existing row for the same
        inputs is only replaced if the new fidelity is higher. Returns True if
        the result was stored."""
        k = point_key(params)
        row = _clean(pd.DataFrame([{**canonical(params), **result}],
                                  index=pd.Index([k], name="key")))
        with self._lock, self._file_lock():
            df = self._load()                      # latest state, incl. other processes
            if k in df.index and df.at[k, "F"] >= result["F"]:
                self.df = df
                return False
            self._write(_merge(df, row))
        return True

    def drop(self, **values):
        """Remove matching rows of the current model version (from disk too),
        so they are recomputed next time. Returns the number of rows removed."""
        with self._lock:
            keys = self.select(**values).index
            with self._file_lock():
                self._write(self._load().drop(keys, errors="ignore"))
        return len(keys)

    def _write(self, df):
        """Atomic write; call with the file lock held."""
        tmp = self.path.with_name(self.path.name + ".tmp")
        df.to_csv(tmp)
        for attempt in range(50):               # Windows: target may be open for reading
            try:
                os.replace(tmp, self.path)      # never leaves a half-written file
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.1)
        self.df = df
        self._mtime = os.stat(self.path).st_mtime_ns

    @contextmanager
    def _file_lock(self, timeout=60.0, stale=120.0):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_name(self.path.name + ".lock")
        t0 = time.time()
        while True:
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(lock) > stale:   # left by a crash
                        os.remove(lock)
                        continue
                except OSError:
                    pass
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"could not acquire {lock}; delete it if no "
                                       "other process is writing results")
                time.sleep(0.05)
        try:
            yield
        finally:
            os.close(fd)
            try:
                os.remove(lock)
            except OSError:
                pass
