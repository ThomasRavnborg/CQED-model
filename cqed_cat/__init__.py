"""Heralded (squeezed) cat states from a SiV-nanocavity system.

Modules
    modelv2 physics: SiVParams, fidelity, heralded states, Wigner functions, optimisers
            (target cat amplitude beta fixed, input amplitude alpha optimised)
    store   ResultStore: the shared, persistent table of optimised points
    sweep   compute_point / run_point / sweep (cached optimisation)
    plots   Wigner figures, sweep plots, cavity-response plots
    guiv2   desktop GUI with presets (python -m cqed_cat.guiv2)

model.py and gui.py are the previous version (alpha fixed, beta optimised); the
rest of the package now uses modelv2.
"""
from .model import (SiVParams, branch_amplitudes, fidelity, infidelity, ideal_fidelity,
                      coherent_baseline, heralded_state, wigner_heralded, wigner_squeezed_cat,
                      optimize, best, natural_point, search_bounds, error_budget, squeezing_dB,
                      OptimisationCancelled)
from .store import ResultStore, DEFAULTS, MODEL_VERSION, canonical, model_inputs, point_key
from .sweep import compute_point, run_point, sweep, point_vector
from .plots import (compute_states, make_figure, show_point, plot_sweep, plot_map,
                    plot_branch_response)
