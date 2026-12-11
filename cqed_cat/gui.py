"""
Desktop GUI for cqed_cat.modelv2

Layout: parameter panel on the left (native input fields), plot area on the
right. Typing values, switching the herald outcome or resizing the window never
recomputes anything. The model, the Wigner functions and the figure are only
generated when you press

    Update     recompute figures and fidelities at the current operating point
    Optimise   global search, best(): differential evolution over the two
               detunings (as in IonQ's find_pi_point), then local polish
    Refine     local Nelder-Mead refinement from the current point, then update

All three run in a background thread, so the window stays responsive; Optimise
and Refine can be cancelled. The figure is rendered once into a bitmap and only
rescaled when the window is resized. Both herald outcomes (even/odd) are
computed at every update, so switching between them is instant.

Requirements: numpy, scipy, matplotlib and one Qt binding
(pip install PySide6   or   pip install PyQt6 / PyQt5).

The target cat size beta and the input squeezing r_in are inputs; the
optimisers choose the input amplitude alpha, the target squeezing r_out (only
for a squeezed input), the detunings and the target phase.

Presets are read from siv_presets.json next to this file (created with the
built-in presets if it is missing); edit it to add or change presets.

Run from the repository root:  python -m cqed_cat.guiv2
"""
import sys
import os
import json
import threading
import traceback
import numpy as np
from dataclasses import replace

import matplotlib
from matplotlib.backends.qt_compat import QtWidgets, QtCore, QtGui

from .model import (SiVParams, optimize, best, squeezing_dB, OptimisationCancelled)
from .plots import compute_states, make_figure, figure_to_rgba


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
Expanding = qenum(QtWidgets.QSizePolicy, "Policy", "Expanding")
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
        ("beta", "target cat β", pos, "amplitude of the target cat (fixed); the input α is optimised"),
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
POINT = [("alpha", "input α"), ("r_out", "target squeezing r<sub>out</sub>"),
         ("dc", "Δ<sub>c</sub> (probe−cavity)"), ("om_p", "ω<sub>p</sub> (probe)"),
         ("phi", "target phase φ")]
POINT_KEYS = [k for k, _ in POINT]


def _fmt(x):
    return f"{x:.6g}"


# --------------------------------------------------------------------------
# presets (all in an editable JSON file)
# --------------------------------------------------------------------------
PRESET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "siv_presets.json")

PRESET_README = [
    "Presets for cqed_cat/guiv2.py. Edit freely; the GUI re-reads this file every time the preset list is opened.",
    "Each preset has an optional 'description' (shown as tooltip) and either or both of:",
    "  'device': {g, kappa_wg, kappa_sc, gamma, ds}  -> sets kappa = kappa_wg + kappa_sc, gamma, C = 4 g^2/(kappa gamma), eta = kappa_wg/kappa, ds",
    "  'values': any GUI input field, applied after 'device'. Field keys: kappa, gamma, C, eta, ds, beta, r_in,",
    "            gamma_d, sigma_sd, sigma_sd_diff, b_flip, p_dark, eta_out, xi, eps_init, rot_err, t_over_T2, eps_ro",
    "Fields a preset does not mention keep their current value. All rates/frequencies in the same unit as kappa.",
    "Keys starting with '_' are ignored. 'Save current...' in the GUI adds a preset with every field to this file."
]

DEFAULT_PRESETS = {
    "GUI default": {
        "description": "kappa = 21.6, gamma = 0.123, C = 105, eta = 0.99, ds = 2 (arbitrary units), "
                       "beta = 1.5, no errors",
        "values": dict(kappa=21.6, gamma=0.123, C=105.0, eta=0.99, ds=2.0, beta=1.5, r_in=0.0,
                       gamma_d=0.0, sigma_sd=0.0, sigma_sd_diff=0.0, b_flip=0.0, p_dark=0.0,
                       eta_out=1.0, xi=1.0, eps_init=0.0, rot_err=0.0, t_over_T2=0.0, eps_ro=0.0)},
    "Knaut-like (IonQ)": {
        "description": "IonQ notebook: g = 3.8, kappa_wg = 60, kappa_sc = 20, gamma = 0.10 GHz, "
                       "ds = 1.05 GHz (matched); C = 7.22, eta = 0.75",
        "device": dict(g=3.8, kappa_wg=60.0, kappa_sc=20.0, gamma=0.10, ds=1.05)},
    "Stas 2026 L (IonQ)": {
        "description": "IonQ notebook: g = 8.8, kappa_wg = 70, kappa_sc = 14, gamma = 0.107 GHz, "
                       "ds = 0.62 GHz; C = 34.5, eta = 0.833",
        "device": dict(g=8.8, kappa_wg=70.0, kappa_sc=14.0, gamma=0.107, ds=0.62)},
}


def device(g, kappa_wg, kappa_sc, gamma, ds):
    """Cavity-QED fields from g, kappa_wg, kappa_sc, gamma, splitting (same units)."""
    kappa = kappa_wg + kappa_sc
    return dict(kappa=kappa, gamma=gamma, C=4 * g ** 2 / (kappa * gamma), eta=kappa_wg / kappa,
                ds=ds)


def preset_values(entry):
    """Input-field values of one preset: 'device' first, then 'values' on top."""
    vals = {}
    if "device" in entry:
        vals.update(device(**{k: float(v) for k, v in entry["device"].items()}))
    vals.update({k: float(v) for k, v in entry.get("values", {}).items()})
    return vals


def load_presets(path=None):
    """Presets from the JSON file; the file is created with the built-in presets
    if it does not exist. Returns ({name: entry}, error message or '')."""
    path = path or PRESET_FILE
    if not os.path.exists(path):
        try:
            save_presets({"_readme": PRESET_README, **DEFAULT_PRESETS}, path)
        except OSError as e:
            return dict(DEFAULT_PRESETS), f"could not create {path}: {e}"
    try:
        with open(path) as f:
            raw = json.load(f)
    except (OSError, ValueError) as e:
        return {}, f"could not read {path}: {e}"
    out, bad = {}, []
    for name, entry in raw.items():
        if name.startswith("_"):
            continue
        try:
            preset_values(entry)
            out[name] = entry
        except Exception:
            bad.append(name)
    return out, (f"ignored malformed presets: {', '.join(bad)}" if bad else "")


def save_presets(presets, path=None):
    path = path or PRESET_FILE
    raw = {}
    try:
        with open(path) as f:
            raw = json.load(f)
    except (OSError, ValueError):
        pass
    keep = {k: v for k, v in raw.items() if k.startswith("_")}   # keep the readme
    keep.setdefault("_readme", PRESET_README)
    with open(path, "w") as f:
        json.dump({**keep, **presets}, f, indent=1)


def _defaults():
    P = SiVParams(eta=0.99, beta=1.5, r_in=0.0)     # no SiV, photonic or spin errors
    vals = {k: float(getattr(P, k)) for _, fs in GROUPS for k, *_ in fs
            if k not in ("C", "ds", "rot_err", "eps_ro")}
    vals.update(C=105.0, ds=2.0, rot_err=P.rot_err1, eps_ro=P.eps_ro_up)
    return P, vals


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


class PresetCombo(QtWidgets.QComboBox):
    """Combo box that re-reads the preset file every time it is opened."""

    def __init__(self, refill):
        super().__init__()
        self._refill = refill

    def showPopup(self):
        self._refill()
        super().showPopup()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, P=None, vals=None, p=(1.5192, 0.0, 24.7163, 3.3939, 0.7714)):
        super().__init__()
        self.setWindowTitle("SiV cavity QED: heralded cat states")
        P0, v0 = _defaults()
        self.P = replace(P or P0, r_bg=0.0)
        self.vals = dict(v0, **(vals or {}))
        self.point = dict(zip(POINT_KEYS, p))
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
        self._show_point()
        self.status.showMessage("Press Update (default operating point) or Optimise to "
                                "generate the figure.")

    # ---------------------------------------------------------------- layout
    def _build(self):
        panel = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(panel)

        box = QtWidgets.QGroupBox("Presets")
        row = QtWidgets.QHBoxLayout(box)
        self.preset_combo = PresetCombo(self._fill_presets)
        self.preset_combo.setToolTip(f"Presets from {PRESET_FILE} (re-read whenever this list "
                                     "is opened). Fields a preset does not mention are kept.")
        self._fill_presets()
        self.preset_combo.activated.connect(lambda i: self._apply_preset(
            self.preset_combo.itemData(i)))
        b_save = QtWidgets.QPushButton("Save current…")
        b_save.setToolTip(f"save all current input values as a preset in {PRESET_FILE}")
        b_save.clicked.connect(self._save_preset)
        row.addWidget(self.preset_combo, 1)
        row.addWidget(b_save)
        lay.addWidget(box)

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
        form.setLabelAlignment(AlignRight)

        def spin(lo, hi, val, tip):
            w = QtWidgets.QSpinBox()
            w.setRange(lo, hi)
            w.setValue(val)
            w.setToolTip(tip)
            return w
        self.pop_spin = spin(4, 100, 15, "differential evolution population per parameter "
                                         "(2 × this many members; IonQ used 30)")
        self.gen_spin = spin(5, 2000, 150, "maximum number of generations (stops earlier when "
                                           "the population has converged)")
        self.nloc_spin = spin(1, 20, 3, "local polishes (all five parameters) from the best "
                                        "distinct members of the final population")
        self.alpha_max = QtWidgets.QLineEdit("10")
        self.alpha_max.setToolTip("upper bound on the input amplitude α")
        form.addRow("population / parameter", self.pop_spin)
        form.addRow("max generations", self.gen_spin)
        form.addRow("local polishes", self.nloc_spin)
        form.addRow("max input α", self.alpha_max)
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
                           "or spin errors. Only η and C (and β, r_in) enter: outputs "
                           "|r↑α⟩, |r↓α⟩ with r↑ = 1 − 2η/(1+C), r↓ = 1 − 2η, target cat of size β "
                           "centred at the origin (no displacement). α and r_out are optimised.",
                "F_base": "Best fidelity of a coherent state with the even target cat (no "
                          "spin-light entanglement needed). F at or below this value does not "
                          "demonstrate a cat; it depends only on β (and r_out).",
                "neg": "Most negative value of the Wigner function of the shown outcome, in the "
                       "convention where the vacuum peak is 1 (πW(x, p); an ideal odd cat has −1). "
                       "In brackets: the same for the target cat. 0 means no negativity.",
                "coh": "which-path coherence |⟨E_d|E_u⟩| of all loss modes at the mean input amplitude"}
        for key, label in [("F_avg", "average F"), ("F_m", "F (shown outcome)"),
                           ("F_base", "coherent-state baseline"),
                           ("F_ideal", "ideal F (η, C only)"), ("ideal_pt", "ideal α, r_out"),
                           ("neg", "largest negativity πW_min"),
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
        btns = QtWidgets.QVBoxLayout(box)
        self.b_update = QtWidgets.QPushButton("Update")
        self.b_ref = QtWidgets.QPushButton("Refine (local)")
        self.b_opt = QtWidgets.QPushButton("Optimise (global)")
        self.b_cancel = QtWidgets.QPushButton("Cancel")
        self.b_save = QtWidgets.QPushButton("Save figure…")
        self.b_update.clicked.connect(lambda: self.run("update"))
        self.b_opt.clicked.connect(lambda: self.run("optimise"))
        self.b_ref.clicked.connect(lambda: self.run("refine"))
        self.b_cancel.clicked.connect(self._stop.set)
        self.b_save.clicked.connect(self._save)
        self.b_cancel.setEnabled(False)
        for b in (self.b_update, self.b_ref, self.b_opt, self.b_cancel, self.b_save):
            b.setSizePolicy(Expanding, qenum(QtWidgets.QSizePolicy, "Policy", "Fixed"))
            btns.addWidget(b)
        self.dirty = QtWidgets.QLabel("")
        self.dirty.setStyleSheet("color: #c05000;")
        self.dirty.setWordWrap(True)
        btns.addWidget(self.dirty)
        btns.addStretch(1)
        box.setMinimumWidth(200)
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

    # ---------------------------------------------------------------- presets
    def _fill_presets(self):
        self.presets, err = load_presets()
        self.preset_combo.clear()
        self.preset_combo.addItem("choose a preset…", None)
        tip_role = qenum(QtCore.Qt, "ItemDataRole", "ToolTipRole")
        for name, entry in self.presets.items():
            self.preset_combo.addItem(name, name)
            self.preset_combo.setItemData(self.preset_combo.count() - 1,
                                          entry.get("description", ""), tip_role)
        if err and hasattr(self, "status"):
            self.status.showMessage(err)

    def _apply_preset(self, name):
        if not name:
            return
        vals = preset_values(self.presets[name])
        unknown = [k for k in vals if k not in self.edits]
        for k, v in vals.items():
            if k in self.edits:
                self.edits[k].setText(_fmt(v))
                self._validate(k)
        self._edit_gen += 1
        self._set_dirty(True)
        self._show_point()
        msg = f"preset '{name}' applied"
        if unknown:
            msg += f"   (unknown fields ignored: {', '.join(unknown)})"
        self.status.showMessage(msg)
        self.preset_combo.setCurrentIndex(0)

    def _save_preset(self):
        try:
            vals = self._read_inputs()
        except ValueError as e:
            self.status.showMessage(str(e))
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "Save preset", "Preset name:")
        name = name.strip()
        if not ok or not name or name.startswith("_"):
            return
        presets, _ = load_presets()
        presets[name] = {"description": "saved from the GUI", "values": vals}
        try:
            save_presets(presets)
        except OSError as e:
            self.status.showMessage(f"could not save presets: {e}")
            return
        self._fill_presets()
        self.status.showMessage(f"preset '{name}' saved to {PRESET_FILE}")

    # ---------------------------------------------------------------- inputs
    def _parse(self, key):
        check = next(c for _, fs in GROUPS for k, _, c, _ in fs if k == key)
        try:
            x = float(self.edits[key].text().strip().replace(",", "."))
        except ValueError:
            return None
        return x if np.isfinite(x) and check[0](x) else None

    def _validate(self, key):
        ok = self._parse(key) is not None
        self.edits[key].setStyleSheet("" if ok else "QLineEdit { background: #ffd0d0; }")
        if ok and key in ("C", "kappa", "gamma"):
            self._show_point()
        return ok

    def _on_edit(self, key):
        self._edit_gen += 1
        self._validate(key)
        self._set_dirty(True)

    def _set_dirty(self, dirty):
        self.dirty.setText("Inputs changed since the figure was generated: "
                           "press Update, Refine or Optimise." if dirty else "")

    def _read_inputs(self):
        bad = [k for k in self.edits if not self._validate(k)]
        if bad:
            raise ValueError("invalid value for: " + ", ".join(bad))
        return {k: self._parse(k) for k in self.edits}

    def _params(self, v):
        P = replace(self.P, kappa=v["kappa"], gamma=v["gamma"], eta=v["eta"],
                    beta=v["beta"], r_in=v["r_in"],
                    gamma_d=v["gamma_d"], sigma_sd=v["sigma_sd"],
                    sigma_sd_diff=v["sigma_sd_diff"], b_flip=v["b_flip"], p_dark=v["p_dark"],
                    eta_out=v["eta_out"], xi=v["xi"], eps_init=v["eps_init"],
                    rot_err1=v["rot_err"], rot_err2=v["rot_err"], t_over_T2=v["t_over_T2"],
                    eps_ro_up=v["eps_ro"], eps_ro_down=v["eps_ro"])
        return P, v["C"], v["ds"]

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
            v = self._read_inputs()
        except ValueError as e:
            self.status.showMessage(str(e))
            return
        P, C, ds = self._params(v)
        p = np.array([self.point[k] for k in POINT_KEYS])
        try:
            amax = float(self.alpha_max.text().replace(",", "."))
            assert 0 < amax < 1e3
        except (ValueError, AssertionError):
            self.status.showMessage("invalid max input α")
            return
        fit_r = P.r_in != 0           # target squeezing is fitted only for a squeezed input
        if not fit_r:
            p[1] = 0.0
        p[0] = min(max(p[0], 0.0), amax)
        best_kw = dict(fit_r=fit_r, alpha_max=amax, popsize=self.pop_spin.value(),
                       maxiter=self.gen_spin.value(), n_local=self.nloc_spin.value())
        self._run_gen = self._edit_gen
        self._stop.clear()
        self._set_busy(True, kind)
        threading.Thread(target=self._work, args=(kind, P, p, C, ds, best_kw), daemon=True).start()

    def _work(self, kind, P, p, C, ds, best_kw):
        """Runs in the worker thread: never touch widgets here, only emit signals."""
        try:
            msg = ""
            prog = lambda i, n: self.bridge.progress.emit(i, n, kind)
            if kind == "optimise":
                F, p, info = best(C, ds, P, progress=prog, stop=self._stop.is_set, **best_kw)
                msg = (f"best(): F = {F:.5f}, {info['nit']} generations, "
                       f"{info['nfev']} evaluations")
                if info["on_bound"]:
                    msg += f"   WARNING: optimum on search bound {info['on_bound']}"
            elif kind == "refine":
                r = optimize(C, ds, P, p, n_starts=3, fit_r=best_kw["fit_r"],
                             alpha_max=best_kw["alpha_max"],
                             progress=prog, stop=self._stop.is_set)
                p, msg = r.x, f"local refine: F = {1 - r.fun:.5f}"
            p = np.array(p, float)
            p[4] %= 2 * np.pi
            self.bridge.progress.emit(0, 0, "computing states and Wigner functions")
            d = compute_states(P, p, C, ds, fit_r=best_kw["fit_r"],
                               alpha_max=best_kw["alpha_max"])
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
            self.status.showMessage({"update": "updating …", "optimise": "running best() …",
                                     "refine": "refining …"}[kind])

    def _on_progress(self, i, n, what):
        if n > 0:
            self.progress.setRange(0, n)
            self.progress.setValue(i)
            self.status.showMessage(f"{what}: step {i} of at most {n}")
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
        self.res["ideal_pt"].setText(f"{d['alpha_ideal']:.3f}, {d['r_ideal']:.3f}")
        self.res["neg"].setText(f"{h['Wmin']:+.4f}   (target {h['Wmin_T']:+.3f})")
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


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    run = getattr(app, "exec", None) or app.exec_
    return run()


if __name__ == "__main__":
    sys.exit(main())
