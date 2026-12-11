"""
Plotting and state-visualisation helpers (no GUI dependencies).

Wigner figures (used by the GUI and show_point)
    compute_states(P, p, C, ds, ...)   exact Wigner functions + figures of merit
    make_figure(d, m)                  3-panel figure: input / output / target
    figure_to_rgba(fig)                render a Figure to an RGBA array

Sweep results (DataFrames from sweep() or ResultStore)
    plot_sweep(df, x, y, hue)          line plots
    plot_map(df, x, y, z)              2-D colour maps
    show_point(row)                    Wigner figure of one stored point

Model diagnostics
    plot_branch_response(P, C, ds, dc, omegas)   |r|, |t| and phases vs probe frequency

Fock-space utilities
    wigner(rho, x, y), cat_ket(beta, theta, r, nmax), to_lab(rho, phi)

Wigner plot coordinates are x/sqrt(pi) and p/sqrt(pi) with x = (a + a^dag)/sqrt(2);
the Wigner function is scaled so the vacuum peak is 1.
"""
import numpy as np
import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.linalg import expm

from .model import (fidelity, wigner_heralded, wigner_squeezed_cat, _propagate,
                     ideal_fidelity, coherent_baseline, branch_amplitudes)
from .store import PARAM_COLS, POINT_COLS, canonical, model_inputs


# --------------------------------------------------------------------------
# Fock-space utilities
# --------------------------------------------------------------------------
def wigner(rho, xvec, yvec):
    """Wigner function of a Fock-basis density matrix (iterative Laguerre method).
    Convention: W(z), z = x + i p, coherent state |a> centred at (Re a, Im a)."""
    M = rho.shape[0]
    X, Y = np.meshgrid(xvec, yvec)
    A = X + 1j * Y
    Wl = [np.exp(-2 * np.abs(A) ** 2).astype(complex)] + [None] * (M - 1)
    W = rho[0, 0].real * Wl[0].real
    for n in range(1, M):
        Wl[n] = 2 * A * Wl[n - 1] / np.sqrt(n)
        W += 2 * np.real(rho[0, n] * Wl[n])
    for m in range(1, M):
        temp = Wl[m].copy()
        Wl[m] = (2 * np.conj(A) * temp - np.sqrt(m) * Wl[m - 1]) / np.sqrt(m)
        W += np.real(rho[m, m] * Wl[m])
        for n in range(m + 1, M):
            temp2 = (2 * A * Wl[n - 1] - np.sqrt(m) * temp) / np.sqrt(n)
            temp = Wl[n].copy()
            Wl[n] = temp2
            W += 2 * np.real(rho[m, n] * Wl[n])
    return 2 / np.pi * W


def wigner_squeezed_coherent(a, r, xvec, yvec):
    """W of D(a)S(r)|0>, a real; r > 0 squeezes the x (amplitude) quadrature."""
    X, Y = np.meshgrid(xvec, yvec)
    return 2 / np.pi * np.exp(-2 * (np.exp(2 * r) * (X - a) ** 2 + np.exp(-2 * r) * Y ** 2))


def cat_ket(beta, theta, r, nmax):
    """[D(beta) + e^{-i theta} D(-beta)] S(r)|0> / N in the Fock basis."""
    Nb = max(3 * (nmax + 1), 150)
    a = np.diag(np.sqrt(np.arange(1, Nb)), 1)
    sq = expm(r / 2 * (a @ a - a.T @ a.T)) @ np.eye(Nb)[0] if r else np.eye(Nb)[0]
    v = expm(beta * (a.T - a)) @ sq + np.exp(-1j * theta) * expm(-beta * (a.T - a)) @ sq
    v = v[:nmax + 1]
    return v / np.linalg.norm(v)


def to_lab(rho, phi):
    """Rotate a Fock-basis density matrix from the target frame by phase phi."""
    n = np.arange(rho.shape[0])
    return rho * np.exp(1j * phi * (n[:, None] - n[None, :]))


# --------------------------------------------------------------------------
# Wigner figures
# --------------------------------------------------------------------------
# Plot coordinates: x = (a + a^dag)/sqrt(2), p = (a - a^dag)/(i sqrt(2)), shown as
# x/sqrt(pi), p/sqrt(pi). Then x/sqrt(pi) = sqrt(2/pi) Re z and the Wigner function
# in these coordinates is (pi/2) W(z): vacuum peak 1, bounded by |W| <= 1.
U_SCALE = np.sqrt(2 / np.pi)
W_SCALE = np.pi / 2


def compute_states(P, p, C, ds, fit_r=True, alpha_max=10.0, npts=None, max_work=6e7):
    """Fidelities and exact Wigner functions for both herald outcomes, plus the
    ideal reference fidelity. p = (alpha, r_out, dc, om_p, phi); the target cat
    amplitude is P.beta. The input is shown as sent (along x); output and
    target are shown in the target frame (cat along x), i.e. without the
    optimised rotation phi, so the input squeezing direction is kept.
    Wmin / Wmin_T: most negative value of the output / target Wigner function,
    with the vacuum peak scaled to 1 (an ideal odd cat has -1).
    All three Wigner functions are evaluated analytically (no Fock truncation).
    The grid is chosen fine enough to resolve the narrowest squeezed width and
    the interference fringes; max_work caps grid points x noise-grid size."""
    alpha, r_out = p[0], p[1]
    beta, r_in = P.beta, P.r_in
    rmax = max(abs(r_in), abs(r_out))
    L = max(max(abs(alpha), beta) + 2.0,  # cats / coherent states
            1.25 * np.exp(rmax) + 0.5,        # ~2.5 sigma of the anti-squeezed quadrature
            2.6 / U_SCALE)                    # at least |x/sqrt(pi)| = 2.6
    if npts is None:
        dx = min(np.exp(-rmax) / 2 / 3, np.pi / (2 * max(beta, 0.3)) / 10)
        npts = int(np.clip(2 * L / dx + 1, 161, 501))
        D = _propagate(p, C, ds, P)
        work = D["W"].size * (1 + (P.n_tau if P.b_flip > 0 else 0)) * 3
        npts = int(min(npts, max(161, np.sqrt(max_work / work))))
    x = np.linspace(-L, L, npts)
    F_avg, info = fidelity(p, C, ds, P, return_details=True)
    F_id, a_id, r_id = ideal_fidelity(P.eta, C, beta, r_in, fit_r=fit_r, alpha_max=alpha_max)
    out = dict(L=L, alpha=alpha, r_in=r_in, beta=beta, r_out=r_out, F_avg=F_avg,
               F_base=coherent_baseline(beta, r_out), npts=npts,
               coherence=info["coherence_|O|"], F_ideal=F_id, alpha_ideal=a_id, r_ideal=r_id,
               W_in=wigner_squeezed_coherent(alpha, r_in, x, x), herald={})
    Wh = wigner_heralded(p, C, ds, P, x)
    for m, theta in ((+1, 0.0), (-1, np.pi)):
        W, pm, Fm, nb = Wh[m]
        W_T = wigner_squeezed_cat(beta, theta, r_out, x)
        out["herald"][m] = dict(pm=pm, F_m=Fm, nbar=nb, W_out=W, W_T=W_T,
                                Wmin=min(float(W.min()) * W_SCALE, 0.0),
                                Wmin_T=min(float(W_T.min()) * W_SCALE, 0.0))
    return out


def _ticks(L):
    """Integer ticks (step 2 for very wide plots) within 0.8 L, so no labels sit
    at the edges; e.g. -2, -1, 0, 1, 2 for L >= 2.5."""
    step = 1.0 if L < 7 else 2.0
    k = int(np.floor(0.8 * L / step))
    return np.arange(-k, k + 1) * step


def _cmap_transparent_centre():
    """RdBu_r whose near-zero values are transparent, so the grid drawn
    underneath stays visible where W ~ 0."""
    from matplotlib.colors import ListedColormap
    c = matplotlib.colormaps["RdBu_r"](np.linspace(0, 1, 256))
    c[:, 3] = np.clip(np.abs(np.linspace(-1, 1, 256)) * 5, 0, 1)
    return ListedColormap(c)


CMAP = _cmap_transparent_centre()


def make_figure(d, m, size=(15, 5.9), dpi=110):
    """Input / output / target Wigner functions with marginals, for herald
    outcome m (+1 even, -1 odd). d is the output of compute_states()."""
    fig = Figure(figsize=size, dpi=dpi)
    FigureCanvasAgg(fig)
    h = d["herald"][m]
    par = "even" if m == +1 else "odd"
    panels = [(d["W_in"], "(i) input state"), (h["W_out"], "(ii) output state"),
              (h["W_T"], f"(iii) target {par} cat state")]
    Lu = d["L"] * U_SCALE
    u = np.linspace(-Lu, Lu, d["W_in"].shape[0])
    du = u[1] - u[0]
    ticks = _ticks(Lu)
    aspect = size[0] / size[1]
    left, bottom, gap, mh = 0.05, 0.09, 0.012, 0.19   # mh: marginal height (fig fraction)
    mw = mh / aspect                                  # same thickness for the right marginal
    w = (0.985 - left - 3 * mw - 2 * gap) / 3         # square main panels
    hgt = w * aspect
    Ws = [W * W_SCALE for W, _ in panels]
    xm = [W.sum(axis=0) * du for W in Ws]       # x marginals (integrate over p)
    pm_ = [W.sum(axis=1) * du for W in Ws]      # p marginals
    mmax = 1.08 * max(max(a.max() for a in xm), max(a.max() for a in pm_))
    grid = dict(color="0.7", lw=0.6, ls="-", alpha=0.7)

    def marginal_style(a):
        a.tick_params(length=0, labelbottom=False, labelleft=False)
        for s in a.spines.values():
            s.set_linewidth(0.8)
        a.set_axisbelow(True)
    main0 = None
    for i, (W, (_, title)) in enumerate(zip(Ws, panels)):
        x0 = left + i * (w + mw + gap)
        ax = fig.add_axes([x0, bottom, w, hgt], sharex=main0, sharey=main0)
        main0 = main0 or ax
        ax.set_axisbelow(True)
        ax.grid(True, zorder=0, **grid)              # underneath the Wigner function
        ax.imshow(W, origin="lower", cmap=CMAP, vmin=-1, vmax=1, zorder=1,
                  extent=[-Lu, Lu, -Lu, Lu], interpolation="bilinear", aspect="auto")
        ax.set_xlim(-Lu, Lu)
        ax.set_ylim(-Lu, Lu)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        if i:
            ax.tick_params(labelleft=False)
        axt = fig.add_axes([x0, bottom + hgt, w, mh], sharex=ax)
        axt.fill_between(u, xm[i], color="0.55", alpha=0.35, lw=0)
        axt.plot(u, xm[i], color="0.2", lw=1)
        axt.set_ylim(0, mmax)
        axt.set_yticks([])
        marginal_style(axt)
        axt.grid(True, axis="x", **grid)
        axt.set_title(title, fontsize=11.5)
        axr = fig.add_axes([x0 + w, bottom, mw, hgt], sharey=ax)
        axr.fill_betweenx(u, pm_[i], color="0.55", alpha=0.35, lw=0)
        axr.plot(pm_[i], u, color="0.2", lw=1)
        axr.set_xlim(0, mmax)
        axr.set_xticks([])
        marginal_style(axr)
        axr.grid(True, axis="y", **grid)
    fig.text(left + (3 * (w + mw) + 2 * gap) / 2, 0.02, r"$x/\sqrt{\pi}$", ha="center", fontsize=12)
    fig.text(0.008, bottom + hgt / 2, r"$p/\sqrt{\pi}$", va="center", rotation=90, fontsize=12)
    return fig


def figure_to_rgba(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def show_point(row, m=+1):
    """Input / output / target Wigner functions of one stored point (a row of
    a sweep DataFrame or store.get()), drawn as in the GUI. Returns the Figure."""
    p = canonical({k: row[k] for k in PARAM_COLS})
    P, C, ds = model_inputs(p)
    x = row[POINT_COLS].to_numpy(float)
    d = compute_states(P, x, C, ds, fit_r=p["fit_r"], alpha_max=p["alpha_max"])
    return make_figure(d, m)


# --------------------------------------------------------------------------
# sweep results
# --------------------------------------------------------------------------
LABELS = {"F": r"$F$", "F_ideal": r"$F_{\rm ideal}$", "F_base": r"$F_{\rm coh}$",
          "F_plus": r"$F_{+}$", "F_minus": r"$F_{-}$", "P_plus": r"$P(+)$",
          "beta": r"$\beta$", "alpha_ideal": r"$\alpha_{\rm ideal}$", "r_out": r"$r_{\rm out}$",
          "dc": r"$\Delta_c$",
          "om_p": r"$\omega_p$", "phi": r"$\varphi$", "coherence": r"$|\langle E_d|E_u\rangle|$",
          "C": r"$C$", "ds": r"$\Delta_s$", "eta": r"$\eta$", "alpha": r"$\alpha$",
          "r_in": r"$r_{\rm in}$", "gamma_d": r"$\gamma_d$", "sigma_sd": r"$\sigma$",
          "sigma_sd_diff": r"$\sigma_\delta$", "eta_out": r"$\eta_{\rm out}$", "xi": r"$\xi$",
          "kappa": r"$\kappa$", "gamma": r"$\gamma$", "nbar_plus": r"$\bar n_+$",
          "b_flip": r"$\gamma_{\rm flip}/\gamma$", "p_dark": r"$p_{\rm dark}$"}


def label(col):
    return LABELS.get(col, col)


def plot_sweep(df, x, y="F", hue=None, ax=None, logx=False, styles=("-", "--", ":", "-."),
               legend=True, **kw):
    """Line plot of one or more result columns y against parameter x, one line
    per value of `hue` (colour) and per y column (line style)."""
    import matplotlib.pyplot as plt
    ys = [y] if isinstance(y, str) else list(y)
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    groups = [(None, df)] if hue is None else sorted(df.groupby(hue), key=lambda g: g[0])
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for gi, (hv, g) in enumerate(groups):
        g = g.sort_values(x)
        for yi, col in enumerate(ys):
            lab = []
            if len(ys) > 1:
                lab.append(label(col))
            if hue is not None:
                lab.append(f"{label(hue)} = {hv:g}" if not isinstance(hv, str) else f"{hue} = {hv}")
            ax.plot(g[x], g[col], styles[yi % len(styles)], marker="o" if yi == 0 else None,
                    ms=3, color=colors[gi % len(colors)], label=", ".join(lab) or None, **kw)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(label(x))
    ax.set_ylabel(label(ys[0]) if len(ys) == 1 else "")
    ax.grid(True, alpha=0.3)
    if legend and (hue is not None or len(ys) > 1):
        ax.legend(fontsize=8)
    return ax


def plot_map(df, x, y, z="F", ax=None, logx=False, logy=False, contours=None, cmap="viridis",
             vmin=None, vmax=None, colorbar=True):
    """2-D colour map of z over the (x, y) grid, with optional contour lines
    (contours = list of levels)."""
    import matplotlib.pyplot as plt
    tab = df.pivot_table(index=y, columns=x, values=z, aggfunc="max").sort_index()
    tab = tab[sorted(tab.columns)]
    X, Y = np.meshgrid(tab.columns.to_numpy(float), tab.index.to_numpy(float))
    ax = ax or plt.subplots(figsize=(6, 4.5))[1]
    m = ax.pcolormesh(X, Y, tab.to_numpy(float), shading="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    if contours is not None:
        cs = ax.contour(X, Y, tab.to_numpy(float), levels=contours, colors="w", linewidths=0.8)
        ax.clabel(cs, fontsize=7, fmt="%g")
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(label(x))
    ax.set_ylabel(label(y))
    if colorbar:
        ax.figure.colorbar(m, ax=ax, label=label(z))
    return ax


# --------------------------------------------------------------------------
# model diagnostics
# --------------------------------------------------------------------------
def plot_branch_response(P, C, ds, dc, omegas, axes=None, mark=None):
    """Cavity response of both spin branches against the probe frequency om_p,
    at fixed probe-cavity detuning dc: loss-port transmission and reflection
    (in %) and their phases (in units of pi). Spin up: transition at om_a = ds;
    spin down: om_a = 0.

    axes  four axes (e.g. from LatexFigure().create(subplots=(2, 2))); a new
          2x2 figure is made if omitted
    mark  probe frequency to mark with a dashed line (e.g. the optimal om_p)
    Returns the axes."""
    import matplotlib.pyplot as plt
    if axes is None:
        axes = plt.subplots(2, 2, figsize=(8, 5), sharex=True)[1]
    axes = np.ravel(axes)
    g = np.sqrt(C * P.kappa * P.gamma / 4)
    omegas = np.asarray(omegas, float)
    branches = [("spin up", "black", branch_amplitudes(P, g, dc, omegas, ds)),
                ("spin down", "red", branch_amplitudes(P, g, dc, omegas, 0.0))]
    for name, col, (r, t, _, _) in branches:
        axes[0].plot(omegas, 100 * np.abs(t) ** 2, color=col, label=name)
        axes[1].plot(omegas, 100 * np.abs(r) ** 2, color=col)
        axes[2].plot(omegas, np.angle(t) / np.pi, color=col)
        axes[3].plot(omegas, np.angle(r) / np.pi, color=col)
    axes[0].set_ylabel("Transmission (%)")
    axes[1].set_ylabel("Reflection (%)")
    axes[2].set_ylabel(r"Transm. phase ($\pi$)")
    axes[3].set_ylabel(r"Refl. phase ($\pi$)")
    for ax in axes[:2]:
        ax.set_ylim(0, 100)
    for ax in axes[2:]:
        ax.set_xlabel(r"Probe frequency $\omega_p$")
    for ax in axes:
        ax.set_xlim(omegas[0], omegas[-1])
        if mark is not None:
            ax.axvline(mark, color="0.4", ls="--", lw=0.8)
    axes[0].legend(fontsize=8)
    return axes
