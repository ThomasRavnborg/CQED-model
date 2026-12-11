"""
Heralded (squeezed) cat-state generation by reflecting a coherent pulse off a
SiV-nanocavity system, including SiV decoherence, photonic losses and spin
control/readout imperfections.

Protocol
--------
  1. initialise spin in |d>             (error eps_init)
  2. pi/2 microwave pulse                (rotation error rot_err1)
  3. reflect a (squeezed) coherent pulse D(alpha)S(r_in)|0>
                                         (spin-dependent reflection r_u, r_d)
  4. pi/2 microwave pulse with phase chi (rotation error rot_err2, chi optimised)
  5. spin readout, outcome m = +1 / -1   (misassignment eps_ro_up / eps_ro_down)
     m = +1 heralds the even cat, m = -1 the odd cat.

The light field is treated in the linear (weak-excitation) regime, exactly as in
the original model: the pulse must be long enough that the photon flux is small
compared with the Purcell-enhanced emitter decay rate. Every channel is then a
beam splitter acting on coherent states, so all overlaps stay analytic.

Input and target
----------------
The target cat size beta and the input squeezing r_in are fixed by the user;
the input amplitude alpha (real) is optimised (r_in > 0 squeezes the
amplitude quadrature). It is written exactly as a Gaussian superposition of
coherent states along a line,
    D(alpha)S(r)|0>  ~  int dt exp(-t^2/2s^2) D(alpha)|v t>,
    s^2 = (e^{2|r|} - 1)/2,  v = i (r > 0) or 1 (r < 0),
so every quantity becomes a double Gaussian integral over (t, t') with complex
quadratic exponent, which is evaluated in closed form. For r_in = 0 this
reduces exactly to the coherent-state expressions.
The target is the squeezed cat [D(beta) + e^{-i theta} D(-beta)] S(r_out)|0>
rotated by phi, centred at the origin (no displacement). The optimised vector is
    p = (alpha, r_out, dc, om_p, phi)

Units: all rates/frequencies in the same units as kappa (e.g. 2pi*GHz).
Spin-coherence time only enters as the ratio t_seq / T2, so it is unit-free.

Decoherence channels
--------------------
  cavity / emitter (in the original model):
    (1 - eta)       intrinsic cavity loss                -> which-path info
    gamma           free-space scattering by the SiV     -> which-path info
  SiV optical:
    gamma_d         pure optical dephasing: broadens the coherent response
                    (gamma/2 -> gamma/2 + gamma_d) and scatters photons
                    incoherently (which-path info, see dephasing_whichpath)
    sigma_sd        quasi-static spectral diffusion, common to both transitions
    sigma_sd_diff   quasi-static fluctuation of the spin-dependent splitting ds
    b_flip          Raman spin flips: gamma_flip / gamma (~1/cyclicity)
    p_dark          emitter non-interacting (wrong charge state, blinking, large
                    spectral jump outside the Gaussian): light sees a bare cavity
  photonic:
    eta_out         transmission from cavity port to where the cat is used
    xi, r_bg        mode overlap of the input/output mode with the cavity-coupled
                    mode, and reflection amplitude of the uncoupled part
  spin:
    eps_init        probability of starting in the wrong spin state
    rot_err1/2      fractional rotation-angle error of the two pi/2 pulses
    t_over_T2,      spin coherence decay exp[-(t_seq/T2)^T2_exponent] during the
    T2_exponent     sequence (2 for a quasi-static bath / T2*, 1 for Markovian)
    eps_ro_up/down  readout misassignment P(report d | u), P(report u | d)
"""

import numpy as np
from dataclasses import dataclass, replace
from scipy.optimize import minimize
from scipy.special import gammaln
from functools import lru_cache


@dataclass
class SiVParams:
    # cavity QED
    kappa: float = 21.6
    gamma: float = 0.123          # radiative decay rate of the optical transition
    eta: float = 0.64             # kappa_wg / kappa
    # target cat and input state D(alpha) S(r_in)|0>
    beta: float = 1.5             # target cat amplitude (fixed); alpha is optimised
    r_in: float = 0.0             # input squeezing; > 0 squeezes the amplitude quadrature
    # SiV optical decoherence
    gamma_d: float = 0.0
    dephasing_whichpath: str = "incoherent"   # "incoherent": dephased photons from the two spin branches never interfere (conservative); "coherent": treat them as a fictitious bath mode
    sigma_sd: float = 0.0
    sigma_sd_diff: float = 0.0
    b_flip: float = 0.0
    p_dark: float = 0.0
    # photonic losses
    eta_out: float = 1.0
    xi: float = 1.0
    r_bg: complex = 0.0
    # spin preparation, control and readout
    eps_init: float = 0.0
    rot_err1: float = 0.0
    rot_err2: float = 0.0
    t_over_T2: float = 0.0
    T2_exponent: float = 2.0
    eps_ro_up: float = 0.0
    eps_ro_down: float = 0.0
    # numerics
    n_quad: int = 12              # min. Gauss-Hermite nodes per spectral-diffusion axis
    n_tau: int = 8                # Gauss-Legendre nodes for the Raman flip time


PARAM_NAMES = ("alpha", "r_out", "dc", "om_p", "phi")
TARGETS = ((+1, 0.0), (-1, np.pi))     # outcome m -> cat parity phase theta


def squeezing_dB(r):
    """Quadrature-variance reduction in dB for squeezing parameter r."""
    return 20 * np.log10(np.e) * r


# --------------------------------------------------------------------------
# target state (coherent-state overlaps; used for tests and plotting)
# --------------------------------------------------------------------------
def _sq_coh_overlap(y, b, r):
    """<D(b) S(r) 0 | y> for coherent amplitude(s) y, real b, real r.
    S(r) = exp[r/2 (a^2 - a^dag^2)]; r > 0 squeezes the quadrature along the
    cat axis (the real axis), r < 0 the orthogonal one."""
    z = y - b
    amp = (np.exp(0.5 * (np.conj(y) * b - y * np.conj(b)))
           * np.exp(-0.5 * np.abs(z) ** 2 - 0.5 * np.conj(z) ** 2 * np.tanh(r))
           / np.sqrt(np.cosh(r)))
    return np.conj(amp)


def _cat_norm(beta, theta, r):
    return 2 * (1 + np.cos(theta) * np.exp(-2 * beta ** 2 * np.exp(2 * r)))


def target_overlap(y, beta, theta, r_sq=0.0):
    """<T_theta | y>, T_theta = N^-1/2 [D(beta) + e^{-i theta} D(-beta)] S(r_sq)|0>."""
    return (_sq_coh_overlap(y, beta, r_sq)
            + np.exp(1j * theta) * _sq_coh_overlap(y, -beta, r_sq)) / np.sqrt(_cat_norm(beta, theta, r_sq))


# --------------------------------------------------------------------------
# Gaussian-integral machinery for squeezed inputs
#   every factor is exp(c + a t + b t' + A t^2 + B t'^2 + X t t'), t, t' real
#   (t labels the ket component, t' the bra component of the input superposition)
# --------------------------------------------------------------------------
class _Q:
    __slots__ = ("c", "a", "b", "A", "B", "X")

    def __init__(self, c=0j, a=0j, b=0j, A=0j, B=0j, X=0j):
        self.c, self.a, self.b, self.A, self.B, self.X = c, a, b, A, B, X

    def __add__(self, o):
        return _Q(self.c + o.c, self.a + o.a, self.b + o.b,
                  self.A + o.A, self.B + o.B, self.X + o.X)

    def map(self, f):
        return _Q(*(f(np.asarray(getattr(self, k))) for k in self.__slots__))

    def ev(self, t, tp):
        """Evaluate on node grids; coefficient arrays get two trailing axes."""
        e = lambda k: np.asarray(getattr(self, k))[..., None, None]
        return (e("c") + e("a") * t + e("b") * tp + e("A") * t ** 2
                + e("B") * tp ** 2 + e("X") * t * tp)


def _bra(q):
    """Turn a ket-side factor f(t) into conj(f(t')) (t' real)."""
    return _Q(np.conj(q.c), 0j, np.conj(q.a), 0j, np.conj(q.A), 0j)


class _Input:
    """D(alpha) S(r)|0> = N int dt exp(-t^2/2s^2) e^{i phase(t)} |alpha + v t>."""

    def __init__(self, alpha, r):
        self.alpha = complex(alpha)
        self.r = float(r)
        self.v = 1j if r > 0 else 1.0 + 0j
        self.s2 = (np.exp(2 * abs(r)) - 1) / 2
        self.sq = self.s2 > 1e-12
        al, v = self.alpha, self.v
        # |z|^2 = n0 + n1 t + t^2,   z = alpha + v t
        self.n0, self.n1 = abs(al) ** 2, 2 * np.real(np.conj(al) * v)
        ph = 0.5 * (al * np.conj(v) - np.conj(al) * v)       # D(alpha)|vt> phase, linear in t
        w = -0.5 / self.s2 if self.sq else 0.0
        self.base = _Q(0j, ph, np.conj(ph), w, w, 0j)
        self.logN = 0.0
        if self.sq:
            self.logN = _logint(self.base + self.env(1.0, 1.0, 1.0), True)[0].real

    def env(self, Kk, Kb, Bx):
        """exp(-Kk|z|^2/2 - Kb|z'|^2/2 + Bx z'^* z): overlap of loss-mode states."""
        al, v = self.alpha, self.v
        if not self.sq:                                   # only t = t' = 0 matters
            return _Q(-0.5 * (Kk + Kb) * self.n0 + Bx * self.n0)
        return _Q(-0.5 * (Kk + Kb) * self.n0 + Bx * self.n0,
                  -0.5 * Kk * self.n1 + Bx * np.conj(al) * v,
                  -0.5 * Kb * self.n1 + Bx * al * np.conj(v),
                  -0.5 * Kk + 0j * Bx, -0.5 * Kb + 0j * Bx, Bx + 0j)

    def poly(self, mom):
        """E[(alpha + v t)(alpha + v t')^*] for the flip prefactor."""
        if mom is None:
            return self.n0
        mu1, mu2, s12 = mom[:3]
        al, v = self.alpha, self.v
        return self.n0 + np.conj(al) * v * mu1 + al * np.conj(v) * mu2 + s12 + mu1 * mu2

    def poly2(self, mom):
        """E[((alpha + v t)(alpha + v t')^*)^2] (Isserlis' theorem)."""
        if mom is None:
            return self.n0 ** 2
        mu1, mu2, s12, s11, s22 = mom
        al, v = self.alpha, self.v
        mf, mg = al + v * mu1, np.conj(al) + np.conj(v) * mu2
        cff, cgg, cfg = v ** 2 * s11, np.conj(v) ** 2 * s22, s12
        return (mf ** 2 * mg ** 2 + mf ** 2 * cgg + mg ** 2 * cff + 4 * mf * mg * cfg
                + cff * cgg + 2 * cfg ** 2)

    def nodes(self, n_gh):
        """Quadrature nodes t_j and complex weights for explicit Fock-space states."""
        if not self.sq:
            return np.zeros(1), np.ones(1, complex)
        x, w = np.polynomial.hermite.hermgauss(n_gh)
        t = np.sqrt(2 * self.s2) * x
        return t, w * np.exp(self.base.a * t)


@lru_cache(maxsize=32)
def _input(alpha, r):
    return _Input(alpha, r)


def _logint(Q, sq):
    """log of int int exp(Q) dt dt' (or Q at t=t'=0 when there is no squeezing),
    plus the Gaussian moments needed for polynomial prefactors."""
    if not sq:
        return np.asarray(Q.c), None
    m11, m22, m12 = -2 * Q.A, -2 * Q.B, -Q.X
    det = m11 * m22 - m12 ** 2
    tr = m11 + m22
    disc = np.sqrt(tr ** 2 - 4 * det + 0j)
    l1, l2 = (tr + disc) / 2, (tr - disc) / 2         # Re > 0: principal logs are correct
    mu1 = (m22 * Q.a - m12 * Q.b) / det
    mu2 = (m11 * Q.b - m12 * Q.a) / det
    logI = (np.log(2 * np.pi) - 0.5 * (np.log(l1) + np.log(l2))
            + Q.c + 0.5 * (Q.a * mu1 + Q.b * mu2))
    return logI, (mu1, mu2, -m12 / det, m22 / det, m11 / det)


def _target_ket(y0, y1, b, r, d=0.0, sq=True):
    """Ket factor <D(b)S(r)0| D(-d) |y0 + y1 t> as a quadratic exponent (b real).
    sq=False returns only the constant term (no input squeezing: t = 0)."""
    c = 0.5 * (np.conj(d) * y0 - d * np.conj(y0))      # phase of D(-d)|y>
    if not sq:
        y0 = y0 - d
        w0 = y0 - b
        return _Q(c + 1j * b * np.imag(y0) - 0.5 * np.abs(w0) ** 2
                  - 0.5 * w0 ** 2 * np.tanh(r) - 0.5 * np.log(np.cosh(r)))
    a = 0.5 * (np.conj(d) * y1 - d * np.conj(y1))
    y0 = y0 - d
    th = np.tanh(r)
    w0 = y0 - b
    c = c + 1j * b * np.imag(y0) - 0.5 * np.abs(w0) ** 2 - 0.5 * w0 ** 2 * th - 0.5 * np.log(np.cosh(r))
    a = a + 1j * b * np.imag(y1) - np.real(np.conj(w0) * y1) - w0 * y1 * th
    A = -0.5 * np.abs(y1) ** 2 - 0.5 * y1 ** 2 * th
    return _Q(c, a, 0j, A + 0j, 0j, 0j)


# --------------------------------------------------------------------------
# cavity QED input-output
# --------------------------------------------------------------------------
def branch_amplitudes(P, g, dc, om_p, om_a):
    """Reflection r and amplitudes into the loss channels per input photon.
    Identical to your amps() for gamma_d = 0. With pure dephasing the optical
    coherence decays at gamma/2 + gamma_d; the rate 2*gamma_d*|sigma|^2 at which
    coherent excitation is converted to incoherent excitation defines G_deph.
    |r|^2 + |t|^2 + |G_rad|^2 + |G_deph|^2 = 1 (checked in self_test)."""
    A = P.gamma / 2 + P.gamma_d - 1j * (om_p - om_a)
    Z = P.kappa / 2 - 1j * dc + g ** 2 / A
    r = 1 - P.eta * P.kappa / Z
    t = -P.kappa * np.sqrt(P.eta * (1 - P.eta)) / Z
    G_rad = -1j * g * np.sqrt(P.gamma * P.kappa * P.eta) / (A * Z)
    G_deph = -1j * g * np.sqrt(2 * P.gamma_d * P.kappa * P.eta) / (A * Z)
    return r, t, G_rad, G_deph


def _gauss_normal(n, sigma, width):
    """Gauss-Hermite nodes/weights for N(0, sigma^2). The node count is raised
    automatically when sigma is large compared with the narrowest spectral
    feature (~ the optical coherence decay rate `width`)."""
    if sigma <= 0:
        return np.zeros(1), np.ones(1)
    n = int(min(max(n, np.ceil(3 * sigma / width)), 150))
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return sigma * x, w / w.sum()


@lru_cache(maxsize=64)
def _sd_grid(n, sigma, sigma_diff, width):
    xc, wc = _gauss_normal(n, sigma, width)
    xd, wd = _gauss_normal(n, sigma_diff, width)
    DC, DD = (a.ravel() for a in np.meshgrid(xc, xd, indexing="ij"))
    return DC, DD, np.outer(wc, wd).ravel()


def _propagate(p, C, ds, P):
    """Per-photon amplitudes of every branch on the spectral-diffusion grid:
       a_s   amplitude into the cat mode (target frame)
       e_s   amplitudes into loss modes shared by both branches (n_env, K)
       q_s   |amplitude|^2 into branch-specific modes (incoherent dephasing)
       l_s   Raman flip probability per photon
    plus the same for a dark emitter (bare cavity)."""
    alpha, r_out, dc, om_p, phi = p
    g = np.sqrt(C * P.kappa * P.gamma / 4)
    rot = np.exp(-1j * phi)              # frame in which the target lies on the real axis
    DC, DD, W = _sd_grid(P.n_quad, P.sigma_sd, P.sigma_sd_diff, P.gamma / 2 + P.gamma_d)
    D = {"W": W}
    om_c = om_p - dc
    so = np.sqrt(P.eta_out)
    for s, om_a in (("u", ds + DC + DD / 2), ("d", DC - DD / 2)):
        r, t, Gr, Gd = branch_amplitudes(P, g, dc, om_p, om_a)
        a_mode = P.xi * r + (1 - P.xi) * P.r_bg          # amplitude in detected spatial mode
        D["a_" + s] = so * a_mode * rot
        E = [np.sqrt(P.xi) * t,                          # cavity loss port
             np.sqrt(P.xi) * Gr,                         # free-space scattering
             np.sqrt(P.xi * (1 - P.xi)) * (r - P.r_bg),  # mode mismatch
             np.sqrt(1 - P.eta_out) * a_mode]            # output loss
        if P.dephasing_whichpath == "coherent":
            E.append(np.sqrt(P.xi) * Gd)
            D["q_" + s] = np.zeros_like(W)
        else:
            D["q_" + s] = P.xi * np.abs(Gd) ** 2         # incoherent scattering
        D["e_" + s] = np.array(E)
        GP = g ** 2 * P.kappa / ((P.kappa / 2) ** 2 + (om_a - om_c) ** 2)  # Purcell rate
        D["l_" + s] = P.b_flip * P.xi * (np.abs(Gr) ** 2 + P.gamma * np.abs(Gd) ** 2 / (P.gamma + GP))
    Z0 = P.kappa / 2 - 1j * dc                           # bare cavity (dark emitter)
    r0 = 1 - P.eta * P.kappa / Z0
    t0 = -P.kappa * np.sqrt(P.eta * (1 - P.eta)) / Z0
    a0 = P.xi * r0 + (1 - P.xi) * P.r_bg
    D["a_0"] = np.atleast_1d(so * a0 * rot)
    D["e_0"] = np.array([[np.sqrt(P.xi) * t0], [np.sqrt(P.xi * (1 - P.xi)) * (r0 - P.r_bg)],
                         [np.sqrt(1 - P.eta_out) * a0]])
    return D


# --------------------------------------------------------------------------
# spin preparation and readout
# --------------------------------------------------------------------------
def _ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]])


def spin_state(P):
    return _spin_state(P.eps_init, P.rot_err1, P.t_over_T2, P.T2_exponent).copy()


@lru_cache(maxsize=64)
def _spin_state(eps_init, rot_err1, t_over_T2, T2_exponent):
    """Spin density matrix (basis u, d) just before the light pulse, with the
    sequence-long spin dephasing already applied (it commutes with the rest)."""
    rho = np.diag([eps_init, 1 - eps_init]).astype(complex)
    R1 = _ry(np.pi / 2 * (1 + rot_err1))
    rho = R1 @ rho @ R1.T
    c = np.exp(-t_over_T2 ** T2_exponent)
    rho[0, 1] *= c
    rho[1, 0] *= c
    return rho


def readout_povm(P):
    """Effective POVM {M+, M-} on the spin before the second pi/2 pulse."""
    Mp, Mm = _readout_povm(P.rot_err2, P.eps_ro_up, P.eps_ro_down)
    return {+1: Mp.copy(), -1: Mm.copy()}


@lru_cache(maxsize=64)
def _readout_povm(rot_err2, eps_ro_up, eps_ro_down):
    R2 = _ry(np.pi / 2 * (1 + rot_err2))
    Pu = R2.T @ np.diag([1.0, 0.0]) @ R2
    Pd = R2.T @ np.diag([0.0, 1.0]) @ R2
    return ((1 - eps_ro_up) * Pu + eps_ro_down * Pd,
            eps_ro_up * Pu + (1 - eps_ro_down) * Pd)


IDEAL_SPIN = (np.full((2, 2), 0.5 + 0j),
              {+1: 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]]),
               -1: 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]])})


# --------------------------------------------------------------------------
# fidelity
# --------------------------------------------------------------------------
def _tau_nodes(n_tau):
    x, w = np.polynomial.legendre.leggauss(n_tau)
    return 0.5 * (x + 1), 0.5 * w


def _pair_terms(D, inp, beta, r_out, n_tau, disp):
    """All Gaussian integrals needed for the fidelity, each a (2, 2) matrix over
    the target components (+beta, -beta) of ket and bra:
       I[(s, s')]  no-Raman-jump terms, s, s' in {u, d}
       Y[s]        Raman flip starting in branch s
       I0          dark emitter."""
    sq, al, v = inp.sq, inp.alpha, inp.v
    sig = np.array([1.0, -1.0])
    W = D["W"]

    def tket(a, extra_dims):
        """target factors for cat amplitude a * (alpha + v t), sigma on axis 0."""
        a = np.asarray(a)
        b = (beta * sig).reshape((2,) + (1,) * a.ndim)
        q = _target_ket(a * al, a * v, b, r_out, disp, sq)
        shp = (2,) + a.shape
        if not sq:
            return _Q(np.broadcast_to(q.c, shp))
        return q.map(lambda x: np.broadcast_to(x, shp))

    def integrate(Q, weights, prefac=None, lam=None):
        lg, mom = _logint(Q, sq)
        val = np.exp(lg - inp.logN)
        if lam is not None:
            val = val * lam * inp.poly(mom)
        return np.sum(val * weights, axis=tuple(range(2, val.ndim)))

    norm2 = {s: np.sum(np.abs(D["e_" + s]) ** 2, axis=0) for s in "ud"}
    E = {s: norm2[s] + D["q_" + s] + D["l_" + s] for s in "ud"}
    T = {s: tket(D["a_" + s], 1) for s in "ud"}
    k_ = lambda q: q.map(lambda x: x[:, None] if x.ndim else x)      # sigma on ket axis
    b_ = lambda q: _bra(q).map(lambda x: x[None, :] if x.ndim else x)
    if not sq:
        k_ = lambda q: _Q(q.c[:, None])
        b_ = lambda q: _Q(np.conj(q.c)[None, :])
    I = {}
    for s, sp in (("u", "u"), ("d", "d"), ("u", "d")):
        Bx = norm2[s] + D["q_" + s] if s == sp else np.sum(np.conj(D["e_" + sp]) * D["e_" + s], axis=0)
        Q = inp.base + k_(T[s]) + b_(T[sp]) + inp.env(E[s], E[sp], Bx)
        I[(s, sp)] = integrate(Q, W)
    Y = {}
    if np.any(D["l_u"] > 0) or np.any(D["l_d"] > 0):
        tau, wt = _tau_nodes(n_tau)
        tau = tau[:, None]
        for s, o in (("u", "d"), ("d", "u")):
            af = tau * D["a_" + s] + (1 - tau) * D["a_" + o]
            Kf = (tau * (norm2[s] + D["q_" + s]) + (1 - tau) * (norm2[o] + D["q_" + o])
                  + tau * (1 - tau) * np.abs(D["a_" + s] - D["a_" + o]) ** 2)
            Tf = tket(af, 2)
            dec = Kf + tau * D["l_" + s]
            Q = inp.base + k_(Tf) + b_(Tf) + inp.env(dec, dec, Kf)
            Y[s] = integrate(Q, wt[:, None] * W[None, :], lam=D["l_" + s][None, :])
    n0 = np.sum(np.abs(D["e_0"]) ** 2, axis=0)
    T0 = tket(D["a_0"], 1)
    Q = inp.base + k_(T0) + b_(T0) + inp.env(n0, n0, n0)
    I0 = integrate(Q, np.ones(1))
    return I, Y, I0


def _core(D, inp, beta, r_out, rho, M, p_dark, n_tau, disp=0.0, details=False):
    I, Y, I0 = _pair_terms(D, inp, beta, r_out, n_tau, disp)
    per_m = {}
    for m, th in TARGETS:
        c = np.array([1.0, np.exp(1j * th)]) / np.sqrt(_cat_norm(beta, th, r_out))
        X = {k: (c @ v @ np.conj(c)) for k, v in I.items()}
        dg = (M[m][0, 0] * rho[0, 0] * X[("u", "u")] + M[m][1, 1] * rho[1, 1] * X[("d", "d")]).real
        cr = 2 * M[m][1, 0] * rho[0, 1] * X[("u", "d")]
        if Y:
            dg += (M[m][1, 1] * rho[0, 0] * (c @ Y["u"] @ np.conj(c))
                   + M[m][0, 0] * rho[1, 1] * (c @ Y["d"] @ np.conj(c))).real
        per_m[m] = (dg, cr, 0.5 * (c @ I0 @ np.conj(c)).real)
    diag = sum(v[0] for v in per_m.values())
    cross = sum(v[1] for v in per_m.values())
    dark = sum(v[2] for v in per_m.values())
    F = (1 - p_dark) * (diag + np.abs(cross)) + p_dark * dark
    if details:
        chi = -np.angle(cross)
        # unnormalised <T_m|rho_m|T_m>; divide by P(m) for the conditional fidelity
        Fm = {m: (1 - p_dark) * (v[0] + (np.exp(1j * chi) * v[1]).real) + p_dark * v[2]
              for m, v in per_m.items()}
        return F, {"chi": chi, "diag": diag, "cross": abs(cross), "dark": dark, "pF_m": Fm}
    return F


def _coherence(D, inp):
    """Which-path coherence |<E_d|E_u>| of all loss modes, averaged over the
    spectral-diffusion grid, for the mean input amplitude alpha."""
    lnO = (-0.5 * np.sum(np.abs(D["e_u"]) ** 2 + np.abs(D["e_d"]) ** 2, axis=0)
           + np.sum(np.conj(D["e_d"]) * D["e_u"], axis=0)
           - 0.5 * (D["q_u"] + D["q_d"] + D["l_u"] + D["l_d"])) * inp.n0
    return float(np.sum(D["W"] * np.abs(np.exp(lnO))))


def fidelity(p, C, ds, P, return_details=False):
    """Average fidelity sum_m p_m <T_m|rho_m|T_m> of the heralded state with the
    target squeezed cat of matching parity, maximised over the readout phase chi.
    p = (alpha, r_out, dc, om_p, phi): input D(alpha)S(r_in)|0>, target cat of
    amplitude P.beta and squeezing r_out."""
    D = _propagate(p, C, ds, P)
    inp = _input(p[0], P.r_in)
    out = _core(D, inp, P.beta, p[1], spin_state(P), readout_povm(P), P.p_dark, P.n_tau,
                details=return_details)
    if return_details:
        F, info = out
        info["coherence_|O|"] = _coherence(D, inp)
        return F, info
    return out


def infidelity(p, C, ds, P):
    return 1 - fidelity(p, C, ds, P)


# --------------------------------------------------------------------------
# ideal reference: resonant probe, spin-down transition uncoupled (g_d = 0),
# no imperfections except the cavity loss (eta) and free-space scattering (C)
# --------------------------------------------------------------------------
def _ideal_D(eta, C):
    ru, rd = 1 - 2 * eta / (1 + C), 1 - 2 * eta
    k = np.sqrt((1 - eta) / eta)
    tu, td = k * (ru - 1), k * (rd - 1)
    Gu = np.sqrt(max(0.0, 1 - ru ** 2 - tu ** 2))
    z = np.zeros(1)
    return {"W": np.ones(1), "a_u": np.array([ru + 0j]), "a_d": np.array([rd + 0j]),
            "e_u": np.array([[tu], [Gu]], complex), "e_d": np.array([[td], [0.0]], complex),
            "q_u": z, "q_d": z, "l_u": z, "l_d": z,
            "a_0": np.zeros(1, complex), "e_0": np.zeros((1, 1), complex)}, ru, rd


def ideal_fidelity(eta, C, beta, r_in=0.0, fit_r=True, alpha_max=10.0):
    """Fidelity of the ideal "sees / does not see the atom" protocol: probe and
    cavity resonant with the spin-up transition, spin-down transition uncoupled
    (g = 0), perfect spin control, no SiV decoherence, eta_out = xi = 1. Only
    the cavity loss (eta) and the free-space scattering (finite C) remain:
        r_up = 1 - 2 eta/(1 + C),   r_down = 1 - 2 eta,
    i.e. output branches |r_up alpha> and |r_down alpha> (no displacement).
    The target cat of amplitude beta is centred at the origin, as in the full
    model, so the fidelity is low when r_down is far from -1 (eta well below 1)
    and tends to 1 for eta -> 1, C -> infinity. alpha (<= alpha_max) and r_out
    (if fit_r) are optimised, starting from alpha = 2 beta/(r_up - r_down).
    Returns (F, alpha, r_out)."""
    D, ru, rd = _ideal_D(eta, C)
    rho, M = IDEAL_SPIN

    def f(x):
        return -_core(D, _input(x[0], r_in), beta, x[1] if fit_r else 0.0, rho, M, 0.0, 1)

    x0 = [min(2 * beta / max(ru - rd, 1e-9), alpha_max), r_in]
    x0 = x0 if fit_r else x0[:1]
    bnds = [(0.0, alpha_max)] + [(-2.0, 2.0)] * (len(x0) - 1)
    r = minimize(f, x0, method="Nelder-Mead", bounds=bnds,
                 options=dict(xatol=1e-7, fatol=1e-10, maxiter=2000))
    return -r.fun, r.x[0], (r.x[1] if fit_r else 0.0)


def coherent_baseline(beta, r_out=0.0):
    """Largest fidelity a coherent state |y> (no spin-light entanglement, herald
    ignored) has with the even target cat: max_y |<T_+|y>|^2. For an
    unsqueezed cat this is slightly above max[(1 + e^{-2 beta^2})/2,
    2 e^{-beta^2}/(1 + e^{-2 beta^2})] (|y| = beta or vacuum). It is the 0.5062
    plateau seen for beta = 1.5. A heralded fidelity at or below this value does
    not demonstrate a cat."""
    f = lambda x: -abs(target_overlap(x[0] + 1j * x[1], beta, 0.0, r_out)) ** 2
    best_val = 0.0
    for y0 in ((0.0, 0.0), (beta, 0.0), (beta / 2, 0.0)):
        r = minimize(f, y0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-12))
        best_val = max(best_val, -r.fun)
    return best_val


# --------------------------------------------------------------------------
# full heralded state in the Fock basis (for Wigner functions, checks, ...)
# --------------------------------------------------------------------------
def coherent_vec(a, nmax):
    a = np.atleast_1d(a)
    n = np.arange(nmax + 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        logamp = n * np.log(np.abs(a)[..., None] + 0j) - 0.5 * gammaln(n + 1)
        v = np.exp(logamp + 1j * n * np.angle(a)[..., None] - 0.5 * np.abs(a)[..., None] ** 2)
    v[..., 0] = np.exp(-0.5 * np.abs(a) ** 2)
    return np.nan_to_num(v.real) + 1j * np.nan_to_num(v.imag)


def input_state(alpha, r_in, nmax, n_gh=40):
    """Input D(alpha)S(r_in)|0> in the Fock basis, built from the same coherent-state
    superposition the model uses (for checks)."""
    inp = _input(alpha, r_in)
    t, w = inp.nodes(n_gh)
    v = (w[:, None] * coherent_vec(inp.alpha + inp.v * t, nmax)).sum(0)
    return v / np.linalg.norm(v)


def _rho_terms(D, inp, n_tau, nmax, n_gh, disp=0.0):
    """Unnormalised cat-mode operators Tr_env(|Phi_s><Phi_s'|) in the Fock basis."""
    t, w = inp.nodes(n_gh)
    al, v = inp.alpha, inp.v
    z = al + v * t
    tj, tl = t[:, None], t[None, :]
    G0 = w[:, None] * np.conj(w)[None, :]
    Nn = np.sum(G0 * np.exp(inp.env(1.0, 1.0, 1.0).ev(tj, tl)))

    def vecs(a):                       # (..., J, N) displaced coherent vectors
        A = np.asarray(a)[..., None] * z - disp
        ph = np.exp(0.5 * (np.conj(disp) * (A + disp) - disp * np.conj(A + disp)))
        return ph[..., None] * coherent_vec(A, nmax)

    def assemble(Vk, Vb, G, wk):
        shape = np.broadcast_shapes(Vk.shape[:-2], G.shape[:-2], np.shape(wk))
        J, N = Vk.shape[-2:]
        Vk = np.broadcast_to(Vk, shape + (J, N)).reshape(-1, J, N)
        Vb = np.broadcast_to(Vb, shape + (J, N)).reshape(-1, J, N)
        G = np.broadcast_to(G, shape + (J, J)).reshape(-1, J, J)
        wk = np.broadcast_to(wk, shape).ravel()
        tmp = np.einsum("kjl,klm->kjm", G, np.conj(Vb))
        return np.einsum("k,kjn,kjm->nm", wk, Vk, tmp)

    norm2 = {s: np.sum(np.abs(D["e_" + s]) ** 2, axis=0) for s in "ud"}
    E = {s: norm2[s] + D["q_" + s] + D["l_" + s] for s in "ud"}
    V = {s: vecs(D["a_" + s]) for s in "ud"}
    R = {}
    for s, sp in (("u", "u"), ("d", "d"), ("u", "d")):
        Bx = norm2[s] + D["q_" + s] if s == sp else np.sum(np.conj(D["e_" + sp]) * D["e_" + s], axis=0)
        G = G0 * np.exp(inp.env(E[s], E[sp], Bx).ev(tj, tl))
        R[(s, sp)] = assemble(V[s], V[sp], G, D["W"]) / Nn
    if np.any(D["l_u"] > 0) or np.any(D["l_d"] > 0):
        tau, wt = _tau_nodes(n_tau)
        tau = tau[:, None]
        pz = z[:, None] * np.conj(z)[None, :]
        for s, o in (("u", "d"), ("d", "u")):
            af = tau * D["a_" + s] + (1 - tau) * D["a_" + o]
            Kf = (tau * (norm2[s] + D["q_" + s]) + (1 - tau) * (norm2[o] + D["q_" + o])
                  + tau * (1 - tau) * np.abs(D["a_" + s] - D["a_" + o]) ** 2)
            dec = Kf + tau * D["l_" + s]
            G = G0 * pz * np.exp(inp.env(dec, dec, Kf).ev(tj, tl))
            Vf = vecs(af)
            R[s] = assemble(Vf, Vf, G, wt[:, None] * D["W"][None, :] * D["l_" + s][None, :]) / Nn
    n0 = np.sum(np.abs(D["e_0"]) ** 2, axis=0)
    G = G0 * np.exp(inp.env(n0, n0, n0).ev(tj, tl))
    V0 = vecs(D["a_0"])
    R["0"] = assemble(V0, V0, G, np.ones(1)) / Nn
    return R


def heralded_state(p, C, ds, P, m, nmax=40, n_gh=40):
    """Normalised cat-mode density matrix for outcome m (+1/-1) and its
    probability, in the frame where the target cat lies on the real axis.
    For a squeezed input the coherent-state superposition is discretised with
    n_gh Gauss-Hermite nodes (the fidelity itself is computed exactly)."""
    _, info = fidelity(p, C, ds, P, return_details=True)
    D = _propagate(p, C, ds, P)
    R = _rho_terms(D, _input(p[0], P.r_in), P.n_tau, nmax, n_gh)
    rho = spin_state(P)
    M = readout_povm(P)[m].astype(complex)
    M[1, 0] *= np.exp(1j * info["chi"])
    M[0, 1] *= np.exp(-1j * info["chi"])
    out = M[0, 0] * rho[0, 0] * R[("u", "u")] + M[1, 1] * rho[1, 1] * R[("d", "d")]
    X = M[1, 0] * rho[0, 1] * R[("u", "d")]
    out += X + X.conj().T
    if "u" in R:
        out += M[1, 1] * rho[0, 0] * R["u"] + M[0, 0] * rho[1, 1] * R["d"]
    out = (1 - P.p_dark) * out + P.p_dark * 0.5 * R["0"]
    out = 0.5 * (out + out.conj().T)
    prob = np.trace(out).real
    return out / prob, prob


# --------------------------------------------------------------------------
# exact Wigner functions (no Fock-space truncation)
# --------------------------------------------------------------------------
def _dyad_Q(ak, ab, inp, zc=None):
    """Exponent of the Wigner function (zc given) or of the trace (zc None) of
    |ak (alpha + v t)><ab (alpha + v t')|, using
        W_{|A><B|}(z) = (2/pi) <B|A> exp[-2 (z - A)(z* - B*)].
    The factor 2/pi is not included."""
    al, v = inp.alpha, inp.v
    A0, A1 = ak * al, ak * v
    B0c, B1c = np.conj(ab * al), np.conj(ab * v)
    c = -0.5 * np.abs(A0) ** 2 - 0.5 * np.abs(B0c) ** 2 + B0c * A0
    a = -np.real(np.conj(A0) * A1) + B0c * A1
    b = -np.real(B0c * np.conj(B1c)) + B1c * A0
    X = B1c * A1
    if zc is not None:
        zs = np.conj(zc)
        c = c - 2 * np.abs(zc) ** 2 + 2 * zc * B0c + 2 * zs * A0 - 2 * A0 * B0c
        a = a + 2 * zs * A1 - 2 * A1 * B0c
        b = b + 2 * zc * B1c - 2 * A0 * B1c
        X = X - 2 * A1 * B1c
    if not inp.sq:
        return _Q(c)
    return _Q(c, a, b, -0.5 * np.abs(A1) ** 2 + 0j, -0.5 * np.abs(B1c) ** 2 + 0j, X)


def _wigner_terms(D, inp, n_tau, zc, nbar=False):
    """Wigner functions (zc: 1-D array of complex grid points), traces (zc None)
    or <a^dag a> (zc None, nbar=True) of the unnormalised operators
    Tr_env(|Phi_s><Phi_s'|)."""
    sq = inp.sq

    def integrate(Q, weights, lam=None, af=None, ab=None):
        lg, mom = _logint(Q, sq)
        val = np.exp(lg - inp.logN)
        if nbar:                       # <B|a^dag a|A> = B^* A <B|A>
            k = af * np.conj(ab)
            val = val * (k * lam * inp.poly2(mom) if lam is not None else k * inp.poly(mom))
        elif lam is not None:
            val = val * lam * inp.poly(mom)
        val = val * weights
        return val.reshape(val.shape[0], -1).sum(1) if zc is not None else val.sum()

    def zgrid(ndim):
        return None if zc is None else zc.reshape((-1,) + (1,) * ndim)

    norm2 = {s: np.sum(np.abs(D["e_" + s]) ** 2, axis=0) for s in "ud"}
    E = {s: norm2[s] + D["q_" + s] + D["l_" + s] for s in "ud"}
    R = {}
    for s, sp in (("u", "u"), ("d", "d"), ("u", "d")):
        Bx = norm2[s] + D["q_" + s] if s == sp else np.sum(np.conj(D["e_" + sp]) * D["e_" + s], axis=0)
        Q = inp.base + inp.env(E[s], E[sp], Bx) + _dyad_Q(D["a_" + s], D["a_" + sp], inp, zgrid(1))
        R[(s, sp)] = integrate(Q, D["W"], af=D["a_" + s], ab=D["a_" + sp])
    if np.any(D["l_u"] > 0) or np.any(D["l_d"] > 0):
        tau, wt = _tau_nodes(n_tau)
        tau = tau[:, None]
        for s, o in (("u", "d"), ("d", "u")):
            af = tau * D["a_" + s] + (1 - tau) * D["a_" + o]
            Kf = (tau * (norm2[s] + D["q_" + s]) + (1 - tau) * (norm2[o] + D["q_" + o])
                  + tau * (1 - tau) * np.abs(D["a_" + s] - D["a_" + o]) ** 2)
            dec = Kf + tau * D["l_" + s]
            Q = inp.base + inp.env(dec, dec, Kf) + _dyad_Q(af, af, inp, zgrid(2))
            R[s] = integrate(Q, wt[:, None] * D["W"][None, :], lam=D["l_" + s][None, :],
                             af=af, ab=af)
    n0 = np.sum(np.abs(D["e_0"]) ** 2, axis=0)
    Q = inp.base + inp.env(n0, n0, n0) + _dyad_Q(D["a_0"], D["a_0"], inp, zgrid(1))
    R["0"] = integrate(Q, np.ones(1), af=D["a_0"], ab=D["a_0"])
    return R


def _combine(R, P, m, chi):
    rho = spin_state(P)
    M = readout_povm(P)[m].astype(complex)
    M[1, 0] *= np.exp(1j * chi)
    out = M[0, 0] * rho[0, 0] * R[("u", "u")] + M[1, 1] * rho[1, 1] * R[("d", "d")]
    out = out + 2 * (M[1, 0] * rho[0, 1] * R[("u", "d")])
    if "u" in R:
        out = out + M[1, 1] * rho[0, 0] * R["u"] + M[0, 0] * rho[1, 1] * R["d"]
    return ((1 - P.p_dark) * out + P.p_dark * 0.5 * R["0"]).real


def wigner_heralded(p, C, ds, P, xvec, yvec=None, chunk=None):
    """Exact Wigner functions of the heralded output states, computed directly
    from the coherent-state representation (Gaussian integrals), so there is no
    Fock-space truncation. Target frame, convention W(z), z = x + i p, vacuum
    peak 2/pi. Returns {m: (W_m (len(yvec) x len(xvec)), P(m), F_m, nbar_m)} with
    F_m = <T_m|rho_m|T_m> the conditional fidelity and nbar_m the mean photon
    number for outcome m (both exact)."""
    yvec = xvec if yvec is None else yvec
    _, info = fidelity(p, C, ds, P, return_details=True)
    D = _propagate(p, C, ds, P)
    inp = _input(p[0], P.r_in)
    X, Y = np.meshgrid(xvec, yvec)
    zc = (X + 1j * Y).ravel()
    tr = _wigner_terms(D, inp, P.n_tau, None)
    size = D["W"].size * (1 + (P.n_tau if P.b_flip > 0 else 0))
    chunk = chunk or max(64, int(4e5 // size))
    parts = [_wigner_terms(D, inp, P.n_tau, zc[i:i + chunk]) for i in range(0, zc.size, chunk)]
    Rz = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    nb = _wigner_terms(D, inp, P.n_tau, None, nbar=True)
    out = {}
    for m in (+1, -1):
        pm = _combine(tr, P, m, info["chi"])
        out[m] = (2 / np.pi * _combine(Rz, P, m, info["chi"]).reshape(X.shape) / pm, float(pm),
                  float(info["pF_m"][m] / pm), float(_combine(nb, P, m, info["chi"]) / pm))
    return out


def wigner_squeezed_cat(beta, theta, r, xvec, yvec=None):
    """Exact Wigner function of N[D(beta) + e^{-i theta} D(-beta)] S(r)|0>, using
    D(beta) S(r) = S(r) D(beta e^r) and W_{S rho S^+}(x, p) = W_rho(x e^r, p e^-r)."""
    yvec = xvec if yvec is None else yvec
    X, Y = np.meshgrid(xvec, yvec)
    b = beta * np.exp(r)
    x, y = X * np.exp(r), Y * np.exp(-r)
    W = (np.exp(-2 * ((x - b) ** 2 + y ** 2)) + np.exp(-2 * ((x + b) ** 2 + y ** 2))
         + 2 * np.cos(theta) * np.exp(-2 * (x ** 2 + y ** 2)) * np.cos(4 * b * y))
    return 2 / np.pi * W / _cat_norm(beta, theta, r)


# --------------------------------------------------------------------------
# optimisation and error budget
# --------------------------------------------------------------------------
class OptimisationCancelled(Exception):
    pass


def _full(x, fit_r):
    x = np.asarray(x, float)
    return x if fit_r else np.insert(x, 1, 0.0)


def _reduce(p, fit_r):
    p = np.asarray(p, float)
    return p if fit_r else np.delete(p, 1)


def _obj(x, C, ds, P, fit_r):
    return infidelity(_full(x, fit_r), C, ds, P)


def _local_bounds(alpha_max, fit_r, dc_bounds=(None, None), om_p_bounds=(None, None),
                  r_bounds=(-1.5, 1.5)):
    b = [(0.0, alpha_max), r_bounds, dc_bounds, om_p_bounds, (None, None)]
    return b if fit_r else [b[0]] + b[2:]


def optimize(C, ds, P, x0, n_starts=6, seed=0, fit_r=True, alpha_max=10.0,
             progress=None, stop=None):
    """Local refinement: Nelder-Mead from p0 = (alpha, r_out, dc, om_p, phi) plus a
    few randomly perturbed starts, with 0 <= alpha <= alpha_max. For a global
    search use best(). fit_r=False keeps r_out = 0. progress(i, n) / stop() are
    optional callbacks. Returns a scipy result whose x is the full p vector."""
    rng = np.random.default_rng(seed)
    x0 = np.asarray(x0, float)
    scale = np.array([0.2 * abs(x0[0]) + 0.1, 0.1, 0.1 * P.kappa, 0.2 * abs(ds) + 0.1, 0.5])
    x0, scale = _reduce(x0, fit_r), _reduce(scale, fit_r)
    x0[0] = np.clip(x0[0], 0.0, alpha_max)
    bnds = _local_bounds(alpha_max, fit_r)
    top = None
    for k in range(n_starts):
        if stop is not None and stop():
            raise OptimisationCancelled
        if progress is not None:
            progress(k, n_starts)
        start = x0 + (0 if k == 0 else rng.normal(0, scale))
        start[0] = np.clip(abs(start[0]), 0.0, alpha_max)
        res = minimize(_obj, start, args=(C, ds, P, fit_r), method="Nelder-Mead", bounds=bnds,
                       options=dict(xatol=1e-7, fatol=1e-10, maxiter=6000, maxfev=12000))
        if top is None or res.fun < top.fun:
            top = res
    top.x = _full(top.x, fit_r)
    top.x[4] %= 2 * np.pi
    return top


def _nominal_reflection(C, ds, P, dc, om_p):
    """Cat-mode amplitudes per photon of both branches at the nominal frequencies."""
    g = np.sqrt(C * P.kappa * P.gamma / 4)
    out = []
    for om_a in (ds, 0.0):
        r = branch_amplitudes(P, g, dc, om_p, om_a)[0]
        out.append(np.sqrt(P.eta_out) * (P.xi * r + (1 - P.xi) * P.r_bg))
    return out


def natural_point(C, ds, P, dc, om_p, alpha_max=10.0):
    """Input amplitude and target angle that put the two output branches on the
    target cat: alpha = 2 beta/|r_u - r_d| (capped at alpha_max) and
    phi = arg(r_u - r_d), from the nominal reflection coefficients."""
    au, ad = _nominal_reflection(C, ds, P, dc, om_p)
    sep = np.abs(au - ad)
    alpha = np.minimum(2 * P.beta / np.maximum(sep, 1e-12), alpha_max)
    return alpha, np.angle(au - ad) % (2 * np.pi)


def search_bounds(C, ds, P):
    """Global search region for (dc, om_p), in the spirit of IonQ's find_pi_point
    (which searches the probe within 2 ds + 1 of the midpoint of the two lines),
    but scale-aware: the probe is searched within 2 ds + w of the midpoint ds/2,
    w = max(ds, gamma (1 + C)) (the Purcell-broadened line width), and the cavity
    over |dc| <= kappa/2 sqrt(C - 1) (beyond that the emitter no longer shifts
    the cavity resonance by more than its line width)."""
    dc_max = P.kappa / 2 * np.sqrt(max(C - 1, 1.0))
    w = max(abs(ds), P.gamma * (1 + C))
    half = 2 * abs(ds) + w
    return (-dc_max, dc_max), (ds / 2 - half, ds / 2 + half)


class _StageCost:
    """Picklable 2-parameter cost for the global stage: for given (dc, om_p)
    alpha and phi follow from natural_point(), r_out = r_in."""

    def __init__(self, C, ds, P, alpha_max, r0):
        self.C, self.ds, self.P, self.alpha_max, self.r0 = C, ds, P, alpha_max, r0

    def point(self, x):
        a, ph = natural_point(self.C, self.ds, self.P, x[0], x[1], self.alpha_max)
        return np.array([float(a), self.r0, x[0], x[1], float(ph)])

    def __call__(self, x):
        return infidelity(self.point(x), self.C, self.ds, self.P)


def _distinct(pop, energies, n, scale):
    """Indices of the n best population members that differ by more than 5 % of
    the search range in some coordinate."""
    kept = []
    for i in np.argsort(energies):
        if all(np.any(np.abs(pop[i] - pop[j]) > 0.05 * scale) for j in kept):
            kept.append(i)
        if len(kept) >= n:
            break
    return kept


def best(C, ds, P, fit_r=True, alpha_max=10.0, popsize=15, maxiter=150, tol=1e-4,
         n_local=3, seed=1, workers=1, dc_bounds=None, om_p_bounds=None,
         progress=None, stop=None):
    """Global optimiser for p = (alpha, r_out, dc, om_p, phi), target cat amplitude
    P.beta fixed. Two stages, following IonQ's find_pi_point:

    1. Differential evolution over the two detunings (dc, om_p) only. For each
       pair, alpha and phi are set so that the two output branches land on the
       target cat (natural_point), r_out = r_in, and the cost is the full-model
       infidelity (all noise channels included). This is IonQ's strategy
       (differential_evolution over probe and cavity detuning, Sobol initial
       population), with the fidelity as the cost instead of T_cat plus a
       phase penalty: the conditional-phase condition is built in through phi.
    2. Local polish over all five parameters (L-BFGS-B, then Nelder-Mead) from
       the n_local best distinct members of the final population.

    popsize, maxiter, tol, seed: differential_evolution settings (popsize is
              per parameter, i.e. 2*popsize members).
    workers:  > 1 evaluates the population in parallel processes.
    dc_bounds, om_p_bounds: search region (default search_bounds()).
    progress(i, n), stop(): optional callbacks; a cancel raises
              OptimisationCancelled.

    Returns (F, p_opt, info) with info = {on_bound, dc_bounds, om_p_bounds,
    nfev, nit}. on_bound lists parameters sitting on a bound of the search
    region, which usually means the optimum lies outside it."""
    from scipy.optimize import differential_evolution
    db, ob = search_bounds(C, ds, P)
    db = dc_bounds or db
    ob = om_p_bounds or ob
    r0 = P.r_in if fit_r else 0.0
    cost = _StageCost(C, ds, P, alpha_max, r0)
    stopped = (lambda: False) if stop is None else stop
    report = (lambda i, n: None) if progress is None else progress
    n_tot = maxiter + n_local
    gen = [0]

    def cb(intermediate_result=None, *a):
        gen[0] += 1
        report(min(gen[0], maxiter), n_tot)
        return bool(stopped())

    de = differential_evolution(cost, [db, ob], popsize=popsize, maxiter=maxiter, tol=tol,
                                init="sobol", seed=seed, polish=False, callback=cb,
                                workers=workers, updating="deferred" if workers != 1 else "immediate")
    if stopped():
        raise OptimisationCancelled
    nfev = de.nfev
    scale = np.array([db[1] - db[0], ob[1] - ob[0]])
    pop = getattr(de, "population", de.x[None])
    en = getattr(de, "population_energies", np.array([de.fun]))
    starts = [cost.point(pop[i]) for i in _distinct(pop, en, n_local, scale)]
    bnds = _local_bounds(alpha_max, fit_r, db, ob)
    top = None
    for k, p0 in enumerate(starts):
        if stopped():
            raise OptimisationCancelled
        x0 = _reduce(p0, fit_r)
        r = minimize(_obj, x0, args=(C, ds, P, fit_r), method="L-BFGS-B", bounds=bnds)
        nfev += r.nfev
        if top is None or r.fun < top.fun:
            top = r
        report(maxiter + k + 1, n_tot)
    r = minimize(_obj, top.x, args=(C, ds, P, fit_r), method="Nelder-Mead", bounds=bnds,
                 options=dict(xatol=1e-8, fatol=1e-12, maxiter=4000))
    nfev += r.nfev
    if r.fun < top.fun:
        top = r
    p = _full(top.x, fit_r)
    p[4] %= 2 * np.pi
    on_bound = [n for n, v, (lo, hi) in (("alpha", p[0], (0.0, alpha_max)),
                                          ("dc", p[2], db), ("om_p", p[3], ob))
                if min(abs(v - lo), abs(v - hi)) < 1e-3 * (1 + abs(hi - lo))]
    return 1 - top.fun, p, {"on_bound": on_bound, "dc_bounds": db, "om_p_bounds": ob,
                            "nfev": nfev, "nit": de.nit}


CHANNELS = {
    "optical pure dephasing":   ("gamma_d", "dephasing_whichpath"),
    "spectral diffusion":       ("sigma_sd", "sigma_sd_diff"),
    "Raman spin flips":         ("b_flip",),
    "dark / ionised emitter":   ("p_dark",),
    "output transmission loss": ("eta_out",),
    "mode mismatch":            ("xi", "r_bg"),
    "spin initialisation":      ("eps_init",),
    "pi/2 rotation errors":     ("rot_err1", "rot_err2"),
    "spin dephasing (T2)":      ("t_over_T2", "T2_exponent"),
    "readout errors":           ("eps_ro_up", "eps_ro_down"),
}


def error_budget(C, ds, P_full, global_each=False, **best_kw):
    """Infidelity with each channel switched on alone, then all.
    The baseline (cavity QED only) is optimised globally with best(); each
    channel is then re-optimised locally from the baseline optimum, or
    globally with best() if global_each=True (slower, more robust)."""
    keep = ("kappa", "gamma", "eta", "beta", "r_in", "n_quad", "n_tau")
    base = SiVParams(**{k: getattr(P_full, k) for k in keep})
    fit_r = best_kw.get("fit_r", True)
    Fb, xb, _ = best(C, ds, base, **best_kw)

    def opt(P):
        if global_each:
            F, x, _ = best(C, ds, P, **best_kw)
            return 1 - F, x
        r = optimize(C, ds, P, xb, n_starts=1, fit_r=fit_r)
        return r.fun, r.x

    print(f"{'channel':28s} {'1-F':>9s} {'added':>9s}")
    print(f"{'baseline (cavity QED only)':28s} {1 - Fb:9.4f} {'':>9s}")
    for name, keys in CHANNELS.items():
        P = replace(base, **{k: getattr(P_full, k) for k in keys})
        if P == base:
            continue
        f, _ = opt(P)
        print(f"{name:28s} {f:9.4f} {f - (1 - Fb):+9.4f}")
    f, x = opt(P_full)
    print(f"{'ALL channels':28s} {f:9.4f} {f - (1 - Fb):+9.4f}")
    print("optimum (alpha, r_out, dc, om_p, phi) =", np.round(x, 4))
    return 1 - f, x


# --------------------------------------------------------------------------
# self test
# --------------------------------------------------------------------------
def _F_original(p, C, ds, kappa=21.6, gamma=0.123, eta=0.64, beta=1.5):
    """Your original function, kept verbatim for regression testing."""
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


def self_test(nmax=50):
    from scipy.linalg import expm
    rng = np.random.default_rng(1)
    # 1) coherent input, all new channels off -> identical to the original model
    err = 0.0
    for _ in range(20):
        al, dc, om_p, phi = rng.normal(0, 1, 4) * [1, 5, 5, 1] + [2, 0, 0, 0]
        C, ds = 20 + 150 * rng.random(), 5 * rng.random()
        err = max(err, abs(_F_original([al, dc, om_p, phi], C, ds)
                           - infidelity([al, 0.0, dc, om_p, phi], C, ds, SiVParams(beta=1.5))))
    print(f"[test] max |F_original - F_new| (coherent input, no extra channels): {err:.1e}")
    # 2) photon-number conservation of the input-output relations incl. dephasing
    r, t, Gr, Gd = branch_amplitudes(SiVParams(gamma_d=0.3), 5.0, 1.3, 0.7, np.linspace(-3, 3, 13))
    print(f"[test] max ||r|^2+|t|^2+|G|^2+|G_d|^2 - 1| : "
          f"{np.max(abs(abs(r)**2 + abs(t)**2 + abs(Gr)**2 + abs(Gd)**2 - 1)):.1e}")
    # 3) squeezed input built from the coherent-state superposition vs expm
    Nb = 3 * nmax
    a = np.diag(np.sqrt(np.arange(1, Nb)), 1)
    ket0 = np.eye(Nb)[0]
    D_ = lambda b: expm(b * a.T - np.conj(b) * a)
    S_ = lambda r: expm(r / 2 * (a @ a - a.T @ a.T))
    err = 0.0
    for al, r in ((1.7, 0.5), (2.2, -0.6)):
        exact = (D_(al) @ S_(r) @ ket0)[:nmax + 1]
        err = max(err, 1 - abs(np.vdot(exact, input_state(al, r, nmax, 60))))
    print(f"[test] input state D(alpha)S(r)|0> from coherent superposition: 1-overlap = {err:.1e}")
    # 4) exact (Gaussian-integral) fidelity vs explicit Fock-space density
    #    matrices, everything on, squeezed input and squeezed target
    for r_in in (0.0, 0.4):
        P = SiVParams(beta=1.5, r_in=r_in, gamma_d=0.03, sigma_sd=0.1, sigma_sd_diff=0.03,
                      b_flip=0.01, p_dark=0.02, eta_out=0.9, xi=0.95, r_bg=0.3, eps_init=0.01,
                      rot_err1=0.02, rot_err2=-0.02, t_over_T2=0.1, eps_ro_up=0.01,
                      eps_ro_down=0.02, n_quad=6, n_tau=4)
        p, C, ds = [2.7, 0.2, 19.4, 4.6, -1.6], 105, 2.0
        F_fock = 0.0
        for m, th in TARGETS:
            T = D_(P.beta) @ S_(p[1]) @ ket0 + np.exp(-1j * th) * D_(-P.beta) @ S_(p[1]) @ ket0
            T = (T / np.linalg.norm(T))[:nmax + 1]
            rho, pm = heralded_state(p, C, ds, P, m, nmax, n_gh=60)
            F_fock += pm * np.vdot(T, rho @ T).real
        print(f"[test] r_in={r_in}: analytic F = {fidelity(p, C, ds, P):.10f},  "
              f"Fock-space F = {F_fock:.10f}")
    # 5) ideal fidelity: analytic coherent-input formula
    eta, C, b = 0.9, 50.0, 1.5
    ru, rd = 1 - 2 * eta / (1 + C), 1 - 2 * eta
    F_id, a_id, _ = ideal_fidelity(eta, C, b, 0.0, fit_r=False)
    print(f"[test] ideal F (eta={eta}, C={C}, beta={b}) = {F_id:.6f}, alpha = {a_id:.4f} "
          f"(branch half-separation alpha (r_u - r_d)/2 = {a_id * (ru - rd) / 2:.4f})")


if __name__ == "__main__":
    self_test()

    C, ds = 105, 2.0                     # cooperativity, spin-dependent optical splitting

    # Illustrative placeholder values - replace with your measured numbers.
    P = SiVParams(
        kappa=21.6, gamma=0.123, eta=0.64, beta=1.5, r_in=0.0,
        gamma_d=0.02, dephasing_whichpath="incoherent",
        sigma_sd=0.05, sigma_sd_diff=0.01,
        b_flip=2e-3, p_dark=0.01,
        eta_out=0.90, xi=0.97, r_bg=0.0,
        eps_init=0.01, rot_err1=0.01, rot_err2=0.01,
        t_over_T2=0.05, T2_exponent=2.0,
        eps_ro_up=0.01, eps_ro_down=0.01,
    )
    F_id, a_id, r_id = ideal_fidelity(P.eta, C, P.beta, P.r_in)
    print(f"ideal fidelity (resonant, g_down = 0): F = {F_id:.4f} at alpha = {a_id:.3f}, r_out = {r_id:.3f}")
    print("\nError budget (each channel alone, re-optimised):")
    F, x = error_budget(C, ds, P)
    F, info = fidelity(x, C, ds, P, return_details=True)
    print(f"optimal readout phase chi = {info['chi']:.3f} rad, mean |<E_d|E_u>| = {info['coherence_|O|']:.3f}")
