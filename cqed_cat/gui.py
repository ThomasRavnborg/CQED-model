"""
Desktop GUI for the cat-state model, backed by the shared result store.

Run from the repository root:

    python -m cqed_cat.gui                    # uses results/results.csv
    python -m cqed_cat.gui --store other.csv

Layout: parameter panel on the left, plot area on the right. Typing values,
switching the herald outcome or resizing the window never recomputes anything.
Work is only done when you press

    Update     redraw figures and fidelities at the current operating point
               (nothing is stored: the operating point is not an optimum)
    Optimise   global search best(). If the store already holds an optimum for
               these inputs it is loaded instead (tick "re-optimise" to search
               again; the stored row is only replaced if F improves)
    Refine     local Nelder-Mead refinement from the current point; the result
               is stored if it beats the stored optimum

Every optimisation result goes into the same ResultStore the notebook uses, so
points optimised here show up in notebook sweeps and vice versa. The status
line under the buttons says whether the current inputs are already stored.

All work runs in a background thread; Optimise and Refine can be cancelled.
Both herald outcomes are rendered at every update, so switching is instant.

Requirements: numpy, scipy, matplotlib, pandas and one Qt binding
(pip install PySide6   or   pip install PyQt6 / PyQt5).
"""
import argparse
import sys
import threading
import traceback

import numpy as np
from matplotlib.backends.qt_compat import QtWidgets, QtCore, QtGui

from .model import squeezing_dB, OptimisationCancelled
from .plots import compute_states, make_figure, figure_to_rgba
from .store import DEFAULT_PATH, ResultStore, canonical, model_inputs
from .sweep import compute_point, point_vector


# --------------------------------------------------------------------------
# Qt5/Qt6 enum compatibility
# --------------------------------------------------------------------------
def qenum(owner, scope, member):
    try:
        return getattr(getattr(owner, scope), member)
    except AttributeError:
        return getattr(owner, member)


AlignRight = qenum(QtCore.Qt, "AlignmentFlag", "AlignRight")
AlignCenter = qenum(QtCore.Qt, "AlignmentFlag", "AlignCenter")
KeepAspect = qenum(QtCore.Qt, "AspectRatioMode", "KeepAspectRatio")
Smooth = qenum(QtCore.Qt, "TransformationMode", "SmoothTransformation")
RGBA8888 = qenum(QtGui.QImage, "Format", "Format_RGBA8888")
Ignored = qenum(QtWidgets.QSizePolicy, "Policy", "Ignored")


# --------------------------------------------------------------------------
# parameter definitions: key, label (rich text), check, tooltip
# --------------------------------------------------------------------------
pos = (lambda x: x > 0, "> 0")
nonneg = (lambda x: x >= 0, ">= 0")
unit = (lambda x: 0 <= x <= 1, "in [0, 1]")
unit_open = (lambda x: 0 < x <= 1, "in (0, 1]")
anyval = (lambda x: True, "a number")
sqz = (lambda x: abs(x) <= 2, "in [-2, 2]")

GROUPS = [
    ("Cavity QED && input", [
        ("kappa", "κ", pos, "cavity energy decay rate (sets the frequency unit)"),
        ("gamma", "γ (radiative)", pos, "radiative decay rate of the optical transition"),
        ("C", "cooperativity C", nonneg, "C = 4g²/(κγ)"),
        ("eta", "η = κ<sub>wg</sub>/κ", unit_open, "fraction of cavity decay into the waveguide"),
        ("ds", "Δ<sub>s</sub> (spin splitting)", anyval,
         "optical frequency difference of the spin-up and spin-down transitions"),
        ("alpha", "input α", nonneg, "coherent amplitude of the input pulse (fixed)"),
        ("r_in", "input squeezing r<sub>in</sub>", sqz,
         "input D(α)S(r)|0>; r > 0 squeezes the amplitude quadrature, r < 0 the phase "
         "quadrature; 8.69·r dB")]),
    ("SiV optical", [
        ("gamma_d", "dephasing γ<sub>d</sub>", nonneg,
         "pure optical dephasing; coherence decays at γ/2 + γ_d"),
        ("sigma_sd", "spectral diffusion σ", nonneg,
         "std of quasi-static frequency offset common to both transitions"),
        ("sigma_sd_diff", "differential σ<sub>δ</sub>", nonneg,
         "std of quasi-static fluctuation of the splitting Δ_s"),
        ("b_flip", "Raman γ<sub>flip</sub>/γ", unit, "spin-flip decay rate relative to γ (~1/cyclicity)"),
        ("p_dark", "p<sub>dark</sub>", unit, "probability that the emitter does not interact")]),
    ("Photonic losses", [
        ("eta_out", "output transm. η<sub>out</sub>", unit_open,
         "transmission from the cavity port to where the cat is used"),
        ("xi", "mode overlap ξ", unit_open, "overlap of the detected mode with the cavity-coupled mode")]),
    ("Spin errors", [
        ("eps_init", "init. error ε<sub>init</sub>", unit, "probability of starting in the wrong spin state"),
        ("rot_err", "rotation error ε<sub>rot</sub>", anyval,
         "fractional rotation-angle error of both π/2 pulses"),
        ("t_over_T2", "t<sub>seq</sub>/T<sub>2</sub>", nonneg, "sequence duration over spin T2"),
        ("eps_ro", "readout error ε<sub>ro</sub>", unit, "spin readout misassignment probability")]),
]
CHECKS = {k: c for _, fs in GROUPS for k, _, c, _ in fs}
POINT = [("beta", "target β"), ("r_out", "target squeezing r<sub>out</sub>"),
         ("dc", "Δ<sub>c</sub> (probe−cavity)"), ("om_p", "ω<sub>p</sub> (probe)"),
         ("phi", "target phase φ")]
POINT_KEYS = [k for k, _ in POINT]
DEFAULT_POINT = (1.3956, 0.0, 24.686, 3.3998, 0.7744)


def _fmt(x):
    return f"{x:.6g}"


# --------------------------------------------------------------------------
# widgets
# --------------------------------------------------------------------------
class PlotView(QtWidgets.QLabel):
    """Shows a pre-rendered figure; resizing only rescales the bitmap."""

    def __init__(self):
        super().__init__("No figure yet: press Update or Optimise")
        self.setAlignment(AlignCenter)
        self.setMinimumSize(300, 150)
        self.setSizePolicy(Ignored, Ignored)
        self._pix = None

    def set_rgba(self, rgba):
        h, w, _ = rgba.shape
        self._buf = np.ascontiguousarray(rgba)
        img = QtGui.QImage(self._buf.data, w, h, 4 * w, RGBA8888).copy()
        self._pix = QtGui.QPixmap.fromImage(img)
        self._rescale()

    def _rescale(self):
        if self._pix is None:
            return
        dpr = self.devicePixelRatioF()
        size = self.size() * dpr
        pix = self._pix.scaled(int(size.width()), int(size.height()), KeepAspect, Smooth)
        pix.setDevicePixelRatio(dpr)
        self.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class Bridge(QtCore.QObject):
    """Signals emitted from the worker thread, delivered in the GUI thread."""
    progress = QtCore.Signal(int, int, str)
    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class MainWindow(QtWidgets.QMainWindow):
    """params: overrides of store.DEFAULTS (any parameter, including ones without
    an input field such as n_quad); point: initial (beta, r_out, dc, om_p, phi)."""

    def __init__(self, store=None, params=None, point=DEFAULT_POINT):
        super().__init__()
        self.setWindowTitle("SiV cavity QED: heralded cat states")
        self.store = store if store is not None else ResultStore()
        self.base = canonical(params or {})          # also holds the hidden parameters
        self.vals = {k: self.base[k] for k in CHECKS if k in self.base}
        self.vals.update(rot_err=self.base["rot_err1"], eps_ro=self.base["eps_ro_up"])
        self.point = dict(zip(POINT_KEYS, point))
        self.result = None           # last computed data
        self.figs = {}               # rendered RGBA bitmaps per herald outcome
        self._edit_gen = 0           # incremented on every edit
        self._run_gen = None
        self._stop = threading.Event()
        self._busy = False
        self.bridge = Bridge()
        self.bridge.progress.connect(self._on_progress)
        self.bridge.finished.connect(self._on_finished)
        self.bridge.failed.connect(self._on_failed)
        self._build()
        row = self.store.get(self._current_params())
        if row is not None:
            self.point = dict(zip(POINT_KEYS, point_vector(row)))
        self._show_point()
        self._update_store_status()
        self.status.showMessage(
            ("Stored optimum loaded. " if row is not None else "")
            + "Press Update to draw the current operating point, or Optimise.")

    # ---------------------------------------------------------------- layout
    def _build(self):
        panel = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(panel)
        self.edits = {}
        for title, fields in GROUPS:
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            form.setLabelAlignment(AlignRight)
            for key, label, check, tip in fields:
                e = QtWidgets.QLineEdit(_fmt(self.vals[key]))
                e.setToolTip(f"{tip}  (must be {check[1]})")
                e.textEdited.connect(lambda text, k=key: self._on_edit(k))
                e.editingFinished.connect(lambda k=key: self._validate(k))
                lab = QtWidgets.QLabel(label)
                lab.setToolTip(tip)
                form.addRow(lab, e)
                self.edits[key] = e
            lay.addWidget(box)

        box = QtWidgets.QGroupBox("Optimiser settings")
        form = QtWidgets.QFormLayout(box)
        self.window_combo = QtWidgets.QComboBox()
        self.window_combo.addItems(["both", "physics", "full"])
        self.window_combo.setToolTip("Δc window for the 'grid' start points: physics window, "
                                     "dc_min = 0, or both")
        self.strategy_combo = QtWidgets.QComboBox()
        self.strategy_combo.addItems(["screen", "grid", "both"])
        self.strategy_combo.setToolTip(
            "screen: evaluate F on a 61×81 (Δc, ω_p) grid with β and φ taken from the nominal "
            "reflection coefficients, then start L-BFGS-B from the 24 best separated points.\n"
            "grid: the original start grid (Δc window × ω_p starts × φ starts).\nboth: both.")
        self.ndc_spin = QtWidgets.QSpinBox()
        self.ndc_spin.setRange(2, 50)
        self.ndc_spin.setValue(8)
        self.jobs_spin = QtWidgets.QSpinBox()
        self.jobs_spin.setRange(1, 64)
        self.jobs_spin.setValue(1)
        self.jobs_spin.setToolTip("parallel processes for best()")
        self.beta_min = QtWidgets.QLineEdit(_fmt(self.base["beta_min"]))
        self.beta_min.setToolTip("lower bound on the target β. With α fixed the optimiser may "
                                 "prefer small cats, which are easier to make; raise this to "
                                 "force a minimum cat size. Part of the store key.")
        self.beta_min.textEdited.connect(lambda text: self._on_edit(None))
        self.force_cb = QtWidgets.QCheckBox("re-optimise even if stored")
        self.force_cb.setToolTip("Optimise normally loads a stored optimum for these inputs. "
                                 "Tick to search again (e.g. with other start points); the "
                                 "stored row is only replaced if F improves.")
        form.addRow("start points", self.strategy_combo)
        form.addRow("Δc window (grid)", self.window_combo)
        form.addRow("Δc starts per sign (grid)", self.ndc_spin)
        form.addRow("processes", self.jobs_spin)
        form.addRow("min target β", self.beta_min)
        form.addRow(self.force_cb)
        lay.addWidget(box)
        lay.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(qenum(QtCore.Qt, "ScrollBarPolicy", "ScrollBarAlwaysOff"))
        scroll.setMinimumWidth(panel.sizeHint().width() + 25)

        # ---- right side: plot on top, operating point / results / actions below
        bottom = QtWidgets.QHBoxLayout()
        box = QtWidgets.QGroupBox("Operating point (set by optimiser)")
        form = QtWidgets.QFormLayout(box)
        form.setLabelAlignment(AlignRight)
        self.locked = {}
        for key, label in POINT + [("g", "g = √(Cκγ/4)")]:
            e = QtWidgets.QLineEdit()
            e.setReadOnly(True)
            e.setStyleSheet("QLineEdit { background: palette(window); }")
            e.setFocusPolicy(qenum(QtCore.Qt, "FocusPolicy", "NoFocus"))
            form.addRow(QtWidgets.QLabel(label), e)
            self.locked[key] = e
        bottom.addWidget(box)

        box = QtWidgets.QGroupBox("Results")
        grid = QtWidgets.QFormLayout(box)
        self.res = {}
        tips = {"F_ideal": "Light either sees the atom or not: resonant probe and cavity, "
                           "spin-down transition uncoupled (g = 0), no SiV decoherence, no photonic "
                           "or spin errors. Only η and C (and the input α, r_in) enter: outputs "
                           "|r↑α⟩, |r↓α⟩ with r↑ = 1 − 2η/(1+C), r↓ = 1 − 2η, target cat centred "
                           "at the origin (no displacement). β ≥ min target β and r_out are "
                           "optimised.",
                "F_base": "Best fidelity of a coherent state with the even target cat (no "
                          "spin-light entanglement needed). F at or below this value does not "
                          "demonstrate a cat; small β targets make it large.",
                "coh": "which-path coherence |⟨E_d|E_u⟩| of all loss modes at the mean input amplitude"}
        for key, label in [("F_avg", "average F"), ("F_m", "F (shown outcome)"),
                           ("F_base", "coherent-state baseline"),
                           ("F_ideal", "ideal F (η, C only)"), ("ideal_pt", "ideal β, r_out"),
                           ("pm", "P(m)"), ("coh", "|⟨E_d|E_u⟩|"), ("nbar", "n̄ output")]:
            l = QtWidgets.QLabel("–")
            lab = QtWidgets.QLabel(label)
            if key in tips or key == "ideal_pt":
                lab.setToolTip(tips.get(key, tips["F_ideal"]))
                l.setToolTip(tips.get(key, tips["F_ideal"]))
            grid.addRow(lab, l)
            self.res[key] = l
        herald = QtWidgets.QHBoxLayout()
        self.rb_even = QtWidgets.QRadioButton("m = +1 (even)")
        self.rb_odd = QtWidgets.QRadioButton("m = −1 (odd)")
        self.rb_even.setChecked(True)
        self.rb_even.toggled.connect(self._show_result)
        herald.addWidget(self.rb_even)
        herald.addWidget(self.rb_odd)
        grid.addRow("herald", herald)
        bottom.addWidget(box)

        box = QtWidgets.QGroupBox("Actions")
        btns = QtWidgets.QGridLayout(box)
        self.b_update = QtWidgets.QPushButton("Update")
        self.b_opt = QtWidgets.QPushButton("Optimise (global)")
        self.b_ref = QtWidgets.QPushButton("Refine (local)")
        self.b_cancel = QtWidgets.QPushButton("Cancel")
        self.b_save = QtWidgets.QPushButton("Save figure…")
        self.b_update.clicked.connect(lambda: self.run("update"))
        self.b_opt.clicked.connect(lambda: self.run("optimise"))
        self.b_ref.clicked.connect(lambda: self.run("refine"))
        self.b_cancel.clicked.connect(self._stop.set)
        self.b_save.clicked.connect(self._save)
        self.b_cancel.setEnabled(False)
        btns.addWidget(self.b_update, 0, 0)
        btns.addWidget(self.b_ref, 0, 1)
        btns.addWidget(self.b_opt, 1, 0)
        btns.addWidget(self.b_cancel, 1, 1)
        btns.addWidget(self.b_save, 2, 0, 1, 2)
        self.dirty = QtWidgets.QLabel("")
        self.dirty.setStyleSheet("color: #c05000;")
        self.dirty.setWordWrap(True)
        btns.addWidget(self.dirty, 3, 0, 1, 2)
        self.store_status = QtWidgets.QLabel("")
        self.store_status.setWordWrap(True)
        self.store_status.setToolTip(str(self.store.path))
        btns.addWidget(self.store_status, 4, 0, 1, 2)
        bottom.addWidget(box)

        self.view = PlotView()
        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        rlay.addWidget(self.view, 1)
        rlay.addLayout(bottom)

        split = QtWidgets.QSplitter()
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        self.status = self.statusBar()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setVisible(False)
        self.status.addPermanentWidget(self.progress)
        self.resize(1500, 820)

    # ---------------------------------------------------------------- inputs
    def _parse(self, key):
        try:
            x = float(self.edits[key].text().strip().replace(",", "."))
        except ValueError:
            return None
        return x if np.isfinite(x) and CHECKS[key][0](x) else None

    def _parse_beta_min(self):
        try:
            b = float(self.beta_min.text().strip().replace(",", "."))
        except ValueError:
            return None
        return b if 0 < b < 20 else None

    def _validate(self, key):
        ok = self._parse(key) is not None
        self.edits[key].setStyleSheet("" if ok else "QLineEdit { background: #ffd0d0; }")
        if ok and key in ("C", "kappa", "gamma"):
            self._show_point()
        return ok

    def _on_edit(self, key):
        self._edit_gen += 1
        if key is not None:
            self._validate(key)
        self._set_dirty(True)
        self._update_store_status()

    def _set_dirty(self, dirty):
        self.dirty.setText("Inputs changed since the figure was generated: "
                           "press Update, Refine or Optimise." if dirty else "")

    def _current_params(self, strict=False):
        """Full parameter dict (store format) from the input fields, or None if
        a field is invalid (strict=True raises ValueError instead)."""
        bad = [k for k in self.edits if not self._validate(k)]
        bmin = self._parse_beta_min()
        if bmin is None:
            bad.append("min target β")
        if bad:
            if strict:
                raise ValueError("invalid value for: " + ", ".join(bad))
            return None
        params = dict(self.base)
        params.update({k: self._parse(k) for k in self.edits}, beta_min=bmin, fit_r="auto")
        return canonical(params)

    def _update_store_status(self):
        params = self._current_params()
        n = len(self.store.current)
        if params is None:
            txt = f"Result store: {n} points."
        else:
            row = self.store.get(params)
            if row is None:
                txt = f"Result store: {n} points; these inputs are not stored yet."
            else:
                txt = (f"Result store: {n} points; stored optimum for these inputs: "
                       f"F = {row['F']:.5f} ({row['method']}, {row['timestamp']}).")
        self.store_status.setText(txt)

    def _show_point(self):
        for k in POINT_KEYS:
            self.locked[k].setText(_fmt(round(self.point[k], 6)))
        r = self.point["r_out"]
        self.locked["r_out"].setText(f"{r:.5f}  ({squeezing_dB(r):+.2f} dB)" if r else "0")
        C, ka, ga = (self._parse(k) for k in ("C", "kappa", "gamma"))
        self.locked["g"].setText(_fmt(np.sqrt(C * ka * ga / 4)) if None not in (C, ka, ga) else "–")

    # ---------------------------------------------------------------- jobs
    def run(self, kind):
        if self._busy:
            return
        try:
            params = self._current_params(strict=True)
        except ValueError as e:
            self.status.showMessage(str(e))
            return
        p = np.array([self.point[k] for k in POINT_KEYS])
        if not params["fit_r"]:          # target squeezing is fitted only for a squeezed input
            p[1] = 0.0
        p[0] = max(p[0], params["beta_min"])
        best_kw = dict(strategy=self.strategy_combo.currentText(),
                       window=self.window_combo.currentText(), n_dc=self.ndc_spin.value(),
                       n_jobs=self.jobs_spin.value())
        self._run_gen = self._edit_gen
        self._stop.clear()
        self._set_busy(True, kind)
        args = (kind, params, p, best_kw, self.force_cb.isChecked())
        threading.Thread(target=self._work, args=args, daemon=True).start()

    def _work(self, kind, params, p, best_kw, force):
        """Runs in the worker thread: never touch widgets here, only emit signals."""
        try:
            msg = ""
            prog = lambda i, n: self.bridge.progress.emit(i, n, kind)
            stored = self.store.get(params)
            if kind == "optimise" and stored is not None and not force:
                p = point_vector(stored)
                msg = (f"loaded stored optimum: F = {stored['F']:.5f} "
                       f"({stored['method']}, {stored['timestamp']})")
            elif kind in ("optimise", "refine"):
                method = "global" if kind == "optimise" else "local"
                r = compute_point(params, method, x0=p, best_kw=best_kw,
                                  progress=prog, stop=self._stop.is_set)
                kept = self.store.put(params, r)
                p = np.array([r[k] for k in POINT_KEYS])
                msg = f"{'best()' if method == 'global' else 'local refine'}: F = {r['F']:.5f}"
                if method == "global":
                    msg += f", {r['nfev']} evaluations"
                    bounds = [b for b in r["on_bound"].split(";") if b]
                    if "beta" in bounds:
                        bounds.remove("beta")
                        msg += "   (β at the min target β)"
                    if bounds:
                        msg += f"   WARNING: optimum on bound {bounds}"
                if kept:
                    msg += "   [stored]"
                else:
                    msg += f"   [store keeps its better F = {self.store.get(params)['F']:.5f}]"
            p = np.array(p, float)
            p[4] %= 2 * np.pi
            self.bridge.progress.emit(0, 0, "computing states and Wigner functions")
            P, C, ds = model_inputs(params)
            d = compute_states(P, p, C, ds, fit_r=params["fit_r"], beta_min=params["beta_min"])
            self.bridge.progress.emit(0, 0, "rendering figure")
            figs = {m: figure_to_rgba(make_figure(d, m)) for m in (+1, -1)}
            self.bridge.finished.emit(dict(kind=kind, p=p, data=d, figs=figs, msg=msg))
        except OptimisationCancelled:
            self.bridge.failed.emit("cancelled")
        except Exception:
            self.bridge.failed.emit(traceback.format_exc())

    def _set_busy(self, busy, kind=""):
        self._busy = busy
        for b in (self.b_update, self.b_opt, self.b_ref):
            b.setEnabled(not busy)
        self.b_cancel.setEnabled(busy and kind in ("optimise", "refine"))
        self.progress.setVisible(busy)
        if busy:
            self.progress.setRange(0, 0)
            self.status.showMessage({"update": "updating …", "optimise": "optimising …",
                                     "refine": "refining …"}[kind])

    def _on_progress(self, i, n, what):
        if n > 0:
            self.progress.setRange(0, n)
            self.progress.setValue(i)
            self.status.showMessage(f"{what}: step {i}/{n}")
        else:
            self.progress.setRange(0, 0)
            self.status.showMessage(what + " …")

    def _on_finished(self, res):
        self._set_busy(False)
        self.point = dict(zip(POINT_KEYS, res["p"]))
        self._show_point()
        self.result, self.figs = res["data"], res["figs"]
        self._show_result()
        self._set_dirty(self._edit_gen != self._run_gen)
        self._update_store_status()
        self.status.showMessage(res["msg"] or "updated")

    def _on_failed(self, msg):
        self._set_busy(False)
        if msg == "cancelled":
            self.status.showMessage("cancelled; operating point unchanged")
        else:
            self.status.showMessage("error (see console)")
            print(msg, file=sys.stderr)

    def _show_result(self):
        if self.result is None:
            return
        m = +1 if self.rb_even.isChecked() else -1
        d, h = self.result, self.result["herald"][m]
        self.res["F_avg"].setText(f"{d['F_avg']:.5f}")
        self.res["F_m"].setText(f"{h['F_m']:.5f}")
        self.res["F_base"].setText(f"{d['F_base']:.5f}")
        self.res["F_ideal"].setText(f"{d['F_ideal']:.5f}")
        self.res["ideal_pt"].setText(f"{d['beta_ideal']:.3f}, {d['r_ideal']:.3f}")
        self.res["pm"].setText(f"{h['pm']:.4f}")
        self.res["coh"].setText(f"{d['coherence']:.4f}")
        self.res["nbar"].setText(f"{h['nbar']:.3f}")
        self.view.set_rgba(self.figs[m])

    def _save(self):
        if self.result is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save figure", "wigner.png", "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            m = +1 if self.rb_even.isChecked() else -1
            make_figure(self.result, m).savefig(path, dpi=200)
            self.status.showMessage(f"saved {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Heralded cat-state GUI")
    ap.add_argument("--store", default=str(DEFAULT_PATH),
                    help="result CSV shared with the notebook (default: %(default)s)")
    args = ap.parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    win = MainWindow(store=ResultStore(args.store))
    win.show()
    run = getattr(app, "exec", None) or app.exec_
    return run()


if __name__ == "__main__":
    sys.exit(main())
