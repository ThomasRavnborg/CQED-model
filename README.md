# CQED cat model

Model of heralded (squeezed) Schrödinger-cat-state generation by reflecting a
coherent pulse off a SiV–nanocavity system. It includes SiV optical
decoherence, photonic losses and spin control/readout errors. The code
computes the exact heralded fidelity, optimises the operating point, sweeps
parameters and visualises the states through their Wigner functions.

Protocol: initialise the spin in |↓⟩, apply a π/2 pulse, reflect
D(α)S(r_in)|0⟩ off the cavity, apply a second π/2 pulse and read out the spin.
The outcome m = +1 heralds the even cat and m = −1 the odd cat. The optimisers
choose the target cat (β, r_out), the detunings (Δc, ωp) and the phase φ.

## Repository layout

```
CQED_cat_model/
├── main.ipynb           ← start here: example usage, parameter sweeps, plots
├── cqed_cat/            the Python package
│   ├── model.py         physics: SiVParams, fidelity, heralded states, Wigner
│   │                    functions, optimisers best()/optimize(), error_budget()
│   ├── store.py         ResultStore: the shared results table (results/results.csv)
│   ├── sweep.py         compute_point / run_point / sweep: cached optimisation
│   ├── plots.py         Wigner figures, sweep plots, cavity-response plot,
│   │                    Fock-space helpers (wigner, cat_ket, to_lab)
│   ├── gui.py           desktop GUI (python -m cqed_cat.gui)
│   └── latexfig.py      LatexFigure: publication-style matplotlib figures
├── tests/
│   ├── test_model.py    numerical consistency checks of the physics
│   └── test_store.py    caching and sharing behaviour of the result store
├── results/
│   └── results.csv      every optimised point (created on first use)
└── requirements.txt
```

The dependencies only point one way: `model` ← `store` ← `sweep` / `plots` ← `gui`.
`model.py` imports nothing from the rest of the package.

## Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.10. The GUI needs one Qt binding (PySide6, PyQt6 or PyQt5).
Run everything from the repository root so that `cqed_cat` can be imported.

## Usage

### Notebook

Open `main.ipynb`. It walks through:

1. **Example usage**: parameters, a cached optimisation of one point, the
   spin-dependent cavity response, fidelities, heralded density matrices and
   Wigner functions.
2. **Sweeps**: C × η, C × Δs against the ideal case, Δs (warm-started), η, a
   2-D C × Δs map, optical dephasing γd and squeezed input.
3. **The result store**: selecting, filtering and dropping stored points.

### GUI

```bash
python -m cqed_cat.gui                     # uses results/results.csv
python -m cqed_cat.gui --store other.csv   # a different store
```

| button | what it does | stored? |
|---|---|---|
| **Update** | redraws the figure at the current operating point | no (not an optimum) |
| **Optimise** | global search `best()`; if the inputs are already stored, the stored optimum is loaded instantly (tick *re-optimise even if stored* to search again) | yes |
| **Refine** | local refinement from the current operating point | yes, if it beats the stored F |

A status line under the buttons shows whether the current inputs are already
stored. At startup the GUI loads the stored optimum for its default inputs, if
there is one.

### From Python

```python
from cqed_cat import ResultStore, run_point, sweep, show_point, plot_sweep

store = ResultStore()                                   # results/results.csv
row = run_point(store, dict(C=105, eta=0.99))           # computed once, then cached
df = sweep(store, dict(eta=0.99), {"C": [20, 50, 100], "ds": [2, 4]}, n_jobs=4)
plot_sweep(df, x="C", y=["F", "F_ideal"], hue="ds")
show_point(row)                                         # input / output / target Wigner functions
```

The model functions can also be called directly, without the store:

```python
from cqed_cat import SiVParams, fidelity, best
P = SiVParams(eta=0.99, alpha=1.5, gamma_d=0.01)
F, p_opt, info = best(C=105, ds=2.0, P=P)        # p = (beta, r_out, dc, om_p, phi)
```

## The result store

All optimisation results from the notebook and the GUI go into **one**
DataFrame, saved as `results/results.csv`.

- **No repeated work.** A point is identified by a hash of every input that
  changes its optimum: all `SiVParams` fields, `C`, `ds`, the constraints
  `beta_min` and `fit_r`, and `MODEL_VERSION`, a hash of `cqed_cat/model.py`.
  `run_point`, `sweep` and the GUI's *Optimise* return a stored point instead of
  recomputing it.
- **Keep the best.** The optimiser's search settings (strategy, start points,
  …) are not part of the key. A row is the best optimum found so far for those
  inputs, and a new result replaces it only if its fidelity is higher
  (`sweep(..., improve=True)`, `run_point(..., force=True)`, GUI *Refine*).
- **Safe sharing.** Every result is written to disk at once, under a lock file,
  as a read-modify-write of the CSV. The notebook and the GUI can run at the
  same time, and each sees the other's new results on its next lookup.
- **Model changes.** Editing `model.py` changes `MODEL_VERSION`. Old rows stay
  in the file, for comparison, but are no longer matched, so points are
  recomputed with the new physics. `store.versions()` counts the rows per
  version. Editing plotting, GUI or sweep code never invalidates results.
- Parameter dicts accept any `SiVParams` field plus `C`, `ds`, `beta_min`
  (default 1.0) and `fit_r` (`"auto"`: fit the target squeezing only if
  `r_in != 0`). `rot_err` and `eps_ro` set both values of their pair. Anything
  you leave out comes from `cqed_cat.store.DEFAULTS`.

## Conventions

- All rates and detunings are in the units of `kappa`. The spin coherence only
  enters as `t_over_T2`.
- The decoherence channels and every `SiVParams` field are documented in the
  docstring at the top of `cqed_cat/model.py`.
- Wigner plots use x/√π and p/√π with x = (a + a†)/√2. W is scaled so the
  vacuum peak is 1. Output and target are shown in the target frame (cat
  along x).

## Tests

```bash
python -m pytest tests
```

`test_model.py` checks the model against the original coherent-state
implementation, photon-number conservation, the squeezed-input decomposition,
the analytic fidelity against explicit Fock-space density matrices (all noise
channels on), and the ideal reference fidelity. It takes a few seconds.
