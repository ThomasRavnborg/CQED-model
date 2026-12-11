"""Numerical consistency checks of the model (formerly CQED_model.self_test).

Run from the repository root:   python -m pytest tests
"""
import numpy as np
import pytest
from scipy.linalg import expm

from cqed_cat.modelv2 import (SiVParams, TARGETS, branch_amplitudes, fidelity, heralded_state,
                              ideal_fidelity, infidelity, input_state, natural_point)


def _F_original(p, C, ds, kappa=21.6, gamma=0.123, eta=0.64, beta=1.5):
    """The original (coherent input, cavity-QED-only) infidelity, kept verbatim
    as a regression reference."""
    def coherent_overlap(a, b):
        return np.exp(-0.5 * (np.abs(a) ** 2 + np.abs(b) ** 2) + np.conj(a) * b)

    def cat_overlap(a, b, th):
        norm = 2 * (1 + np.exp(-2 * np.abs(b) ** 2) * np.cos(th))
        return (coherent_overlap(a, b) + np.exp(-1j * th) * coherent_overlap(a, -b)) / np.sqrt(norm)

    def amps(g, om_p, dc, om_a):
        Z = kappa / 2 - 1j * dc + g ** 2 / (gamma / 2 - 1j * (om_p - om_a))
        r = 1 - eta * kappa / Z
        t = -kappa * np.sqrt(eta * (1 - eta)) / Z
        G = -1j * g * np.sqrt(gamma * kappa * eta) / ((gamma / 2 - 1j * (om_p - om_a)) * Z)
        return r, np.array([t, G])

    alpha, dc, om_p, phi = p
    g = np.sqrt(C * kappa * gamma / 4)
    ru, eu = amps(g, om_p, dc, ds)
    rd, ed = amps(g, om_p, dc, 0)
    b = beta * np.exp(1j * phi)
    D = np.exp(-0.5 * alpha ** 2 * np.sum(abs(eu - ed) ** 2))
    diag, X = 0, 0
    for m, th in [(1, 0), (-1, np.pi)]:
        u, d = cat_overlap(ru * alpha, b, th), cat_overlap(rd * alpha, b, th)
        diag += abs(u) ** 2 + abs(d) ** 2
        X += m * D * u * np.conj(d)
    return 1 - (diag + 2 * abs(X)) / 4


NMAX = 50
_Nb = 3 * NMAX
_a = np.diag(np.sqrt(np.arange(1, _Nb)), 1)
_ket0 = np.eye(_Nb)[0]


def _D(b):
    return expm(b * _a.T - np.conj(b) * _a)


def _S(r):
    return expm(r / 2 * (_a @ _a - _a.T @ _a.T))


def test_matches_original_model():
    """Coherent input, all extra channels off: identical to the original model."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        al, dc, om_p, phi = rng.normal(0, 1, 4) * [1, 5, 5, 1] + [2, 0, 0, 0]
        C, ds = 20 + 150 * rng.random(), 5 * rng.random()
        new = infidelity([al, 0.0, dc, om_p, phi], C, ds, SiVParams(beta=1.5))
        assert abs(_F_original([al, dc, om_p, phi], C, ds) - new) < 1e-12


def test_photon_number_conservation():
    """|r|^2 + |t|^2 + |G_rad|^2 + |G_deph|^2 = 1, including pure dephasing."""
    r, t, Gr, Gd = branch_amplitudes(SiVParams(gamma_d=0.3), 5.0, 1.3, 0.7, np.linspace(-3, 3, 13))
    total = abs(r) ** 2 + abs(t) ** 2 + abs(Gr) ** 2 + abs(Gd) ** 2
    np.testing.assert_allclose(total, 1.0, atol=1e-12)


@pytest.mark.parametrize("alpha, r", [(1.7, 0.5), (2.2, -0.6)])
def test_squeezed_input_superposition(alpha, r):
    """D(alpha)S(r)|0> built from the coherent-state superposition vs expm."""
    exact = (_D(alpha) @ _S(r) @ _ket0)[:NMAX + 1]
    assert 1 - abs(np.vdot(exact, input_state(alpha, r, NMAX, 60))) < 1e-6


@pytest.mark.parametrize("r_in", [0.0, 0.4])
def test_analytic_fidelity_matches_fock_space(r_in):
    """Exact Gaussian-integral fidelity vs explicit Fock-space density matrices,
    with every noise channel on and squeezed input/target."""
    P = SiVParams(beta=1.5, r_in=r_in, gamma_d=0.03, sigma_sd=0.1, sigma_sd_diff=0.03,
                  b_flip=0.01, p_dark=0.02, eta_out=0.9, xi=0.95, r_bg=0.3, eps_init=0.01,
                  rot_err1=0.02, rot_err2=-0.02, t_over_T2=0.1, eps_ro_up=0.01,
                  eps_ro_down=0.02, n_quad=6, n_tau=4)
    p, C, ds = [2.7, 0.2, 19.4, 4.6, -1.6], 105, 2.0
    F_fock = 0.0
    for m, th in TARGETS:
        T = _D(P.beta) @ _S(p[1]) @ _ket0 + np.exp(-1j * th) * _D(-P.beta) @ _S(p[1]) @ _ket0
        T = (T / np.linalg.norm(T))[:NMAX + 1]
        rho, pm = heralded_state(p, C, ds, P, m, NMAX, n_gh=60)
        F_fock += pm * np.vdot(T, rho @ T).real
    assert abs(fidelity(p, C, ds, P) - F_fock) < 1e-8


def test_ideal_fidelity_lossless_limit():
    """eta = 1, C -> infinity: r_up -> 1, r_down = -1, so alpha = beta gives the
    target cat exactly."""
    F_id, a_id, _ = ideal_fidelity(1.0, 1e8, 1.5, 0.0, fit_r=False)
    assert F_id == pytest.approx(1.0, abs=1e-6)
    assert a_id == pytest.approx(1.5, abs=1e-3)


def test_ideal_fidelity_reference():
    """Ideal 'sees / does not see the atom' case: optimising alpha does at least
    as well as the natural start alpha = 2 beta / (r_up - r_down)."""
    eta, C, beta = 0.9, 50.0, 1.5
    ru, rd = 1 - 2 * eta / (1 + C), 1 - 2 * eta
    F_id, a_id, _ = ideal_fidelity(eta, C, beta, 0.0, fit_r=False)
    F_nat, _, _ = ideal_fidelity(eta, C, beta, 0.0, fit_r=False, alpha_max=2 * beta / (ru - rd))
    assert 0.5 < F_id < 1
    assert F_id >= F_nat - 1e-9


def test_natural_point_caps_alpha():
    P = SiVParams(beta=1.5)
    a, ph = natural_point(105, 2.0, P, 24.7, 3.4, alpha_max=10.0)
    assert 0 < a <= 10.0 and 0 <= ph < 2 * np.pi
    a_cap, _ = natural_point(105, 2.0, P, 24.7, 3.4, alpha_max=0.1)
    assert a_cap == pytest.approx(0.1)
