import os
import json
import string
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

# CSS pixels per typographic point (browser convention)
PX_PER_PT = 96 / 72

# Serif stack for the browser; first available font is used
SCREEN_FONT = "CMU Serif, Latin Modern Roman, Computer Modern, Times New Roman, serif"

# Tag for helper traces/shapes added by interactive(); they are never exported
CURSOR_TAG = "latexfig-cursor"

# Fixed-width readouts so every slider track has the same length
CONTROLS_CSS = """<style>
.lf-controls .widget-readout {
    width: 5em !important; min-width: 5em !important; max-width: 5em !important;
    text-align: right;
}
.lf-controls .widget-label-basic { margin-right: 0; }
</style>"""


class LatexFigure:
    """
    Helper class for publication-ready figures.

    Workflow:
    - Figures generated at full LaTeX textwidth
    - LaTeX controls scaling
    - Fonts remain consistent

    Static figures:       create() -> matplotlib
    Interactive figures:  create_interactive() -> Plotly FigureWidget with the
                          same size/style, interactive() adds sliders, and
                          to_matplotlib()/the "Save PDF" button export the current
                          state through create(), so the PDF is identical in
                          style to every other figure.
    """

    def __init__(self, textwidth_pt=452, font_size=9, render_latex=False, screen_scale=1.25):

        self.textwidth_pt = textwidth_pt
        self.font_size = font_size
        self.latex = render_latex
        self.screen_scale = screen_scale  # enlarges the interactive version on screen only

        self._set_style()

    # ------------------------------------------------------------------
    # Matplotlib (unchanged apart from save() returning the path)
    # ------------------------------------------------------------------
    def _set_style(self):

        plt.rcParams.update({
            "text.usetex": self.latex,

            "font.family": "serif",
            "mathtext.fontset": "cm",

            "font.size": self.font_size,
            "axes.labelsize": self.font_size,
            "axes.titlesize": self.font_size,

            "legend.fontsize": self.font_size * 0.9,
            "xtick.labelsize": self.font_size * 0.9,
            "ytick.labelsize": self.font_size * 0.9,

            "axes.linewidth": 0.8,

            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,

            "figure.dpi": 200,
            "savefig.dpi": 300,
        })

    def _figsize(self, width, nrows, ncols, aspect_ratio):

        inches_per_pt = 1 / 72.27
        width_in = self.textwidth_pt * inches_per_pt * width
        height_in = width_in * aspect_ratio * nrows / ncols

        return width_in, height_in

    def _style_axes(self, axes, style, grid, minor):

        for ax in axes:

            if style == 'default':
                ax.tick_params(which='both', direction='in', top=True, right=True)
                for spine in ax.spines.values():
                    spine.set_linewidth(0.8)

            if style == 'minimalist':
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.tick_params(which='both', top=False, right=False)

            if style == 'bands':
                ax.tick_params(which='both', direction='out', top=False, right=False)

            if minor:
                ax.xaxis.set_minor_locator(AutoMinorLocator(2))
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))

            if grid:
                ax.grid(True, which="major", ls="--", lw=0.6, alpha=0.7)
                ax.grid(True, which="minor", ls=":", lw=0.5, alpha=0.5)

    def _add_panel_labels(self, axes, offset=(0.02, 0.95)):

        for i, ax in enumerate(axes):

            label = f"({string.ascii_lowercase[i]})"

            ax.text(
                offset[0],
                offset[1],
                label,
                transform=ax.transAxes,
                fontweight="bold",
                va="top",
                ha="left",
            )

    def create(self, width=1.0, AR=0.62, subplots=(1, 1), style='default', grid=False, minor=True, panel_labels=False, **kwargs):
        """Create a matplotlib figure and style the axes.
        Arguments:
        - width: fraction of LaTeX textwidth to use for figure width (e.g. 0.8 for 80% of textwidth)
        - AR: the aspect ratio of the figure
        - subplots: tuple of (nrows, ncols) for the number of subplots
        - style: 'default', 'minimalist' or 'bands'
        - grid: whether to show grid lines
        - minor: whether to show minor ticks
        - panel_labels: whether to add panel labels (a), (b), etc.
        - kwargs: additional keyword arguments to pass to plt.subplots()
        Returns:
        - fig, axes (axes is always a flat array)
        """

        if width <= 0 or width > 1:
            raise ValueError("Width fraction must be between 0 and 1")

        fig, axes = plt.subplots(*subplots,
                                 figsize=self._figsize(width, *subplots, aspect_ratio=AR),
                                 constrained_layout=True, **kwargs)

        axes = np.atleast_1d(axes).ravel()

        self._style_axes(axes, style, grid, minor)

        if panel_labels:
            self._add_panel_labels(axes)

        return fig, axes

    def save(self, fig, filename="figure", dir="figures"):

        os.makedirs(dir, exist_ok=True)

        path = os.path.join(dir, f"{filename}.pdf")

        fig.savefig(path, bbox_inches="tight")

        return path

    # ------------------------------------------------------------------
    # Plotly (interactive) counterpart
    # ------------------------------------------------------------------
    def _px(self, pt):
        """Convert points to on-screen pixels."""
        return pt * PX_PER_PT * self.screen_scale

    @staticmethod
    def _axis_suffix(index):
        return "" if index == 0 else str(index + 1)

    @staticmethod
    def _axis_index(axis_ref):
        """'x' -> 0, 'x2' -> 1, ..."""
        if not axis_ref or len(axis_ref) == 1:
            return 0
        return int(axis_ref[1:]) - 1

    def _plotly_template(self):
        import plotly.graph_objects as go

        fs = self.font_size
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        return go.layout.Template(
            layout=dict(
                font=dict(family=SCREEN_FONT, size=self._px(fs), color="black"),
                plot_bgcolor="white",
                paper_bgcolor="white",
                #colorway=colors,  # same colour cycle as matplotlib
                hovermode="closest",
                hoverlabel=dict(bgcolor="white", bordercolor="black",
                                font=dict(family=SCREEN_FONT, size=self._px(0.9 * fs))),
                legend=dict(x=0.98, y=0.98, xanchor="right", yanchor="top",
                            bgcolor="rgba(255,255,255,0.8)", bordercolor="#cccccc",
                            borderwidth=1, font=dict(size=self._px(0.9 * fs))),
            ),
            data=dict(scatter=[go.Scatter(
                line=dict(width=self._px(1.5)),   # matplotlib default line width
                marker=dict(size=self._px(6)),    # matplotlib default marker size
            )]),
        )

    def _plotly_axis_style(self, style, grid, minor):
        fs = self.font_size
        lw = self._px(0.8)

        axis = dict(
            showline=True, linecolor="black", linewidth=lw,
            zeroline=False, showgrid=False,
            ticklen=self._px(3.5), tickwidth=lw, tickcolor="black",
            tickfont=dict(size=self._px(0.9 * fs)),
            title_font=dict(size=self._px(fs)),
        )
        minor_ticks = dict(ticklen=self._px(2), tickwidth=self._px(0.6), tickcolor="black")

        if style == "default":        # box, inward ticks on all four sides
            axis.update(ticks="inside", mirror="ticks")
        elif style == "minimalist":   # no top/right spines
            axis.update(ticks="inside", mirror=False)
        elif style == "bands":        # box, outward ticks on bottom/left only
            axis.update(ticks="outside", mirror=True)
        else:
            raise ValueError("style must be 'default', 'minimalist' or 'bands'")

        minor_ticks["ticks"] = axis["ticks"] if minor else ""

        if grid:
            axis.update(showgrid=True, gridcolor="rgba(176,176,176,0.7)",
                        griddash="dash", gridwidth=self._px(0.6))
            minor_ticks.update(showgrid=minor, gridcolor="rgba(176,176,176,0.5)",
                               griddash="dot", gridwidth=self._px(0.5))

        axis["minor"] = minor_ticks
        return axis

    def create_interactive(self, width=1.0, AR=0.62, subplots=(1, 1), style='default',
                           grid=False, minor=True, panel_labels=False,
                           xdtick=None, ydtick=None, **kwargs):
        """Create a Plotly FigureWidget with the same size and style as create().

        Same arguments as create(), plus:
        - xdtick / ydtick: optional fixed major tick spacing (minor ticks at half of it,
          like AutoMinorLocator(2)). Also used in the exported PDF.
        - kwargs: passed to plotly.subplots.make_subplots (e.g. shared_xaxes=True)
        Returns:
        - fig: go.FigureWidget. Subplot k (row-major, like axes.ravel()) is
          row = k // ncols + 1, col = k % ncols + 1.
        """
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        if width <= 0 or width > 1:
            raise ValueError("Width fraction must be between 0 and 1")

        nrows, ncols = subplots
        w_in, h_in = self._figsize(width, nrows, ncols, AR)
        fs = self.font_size

        fig = go.FigureWidget(make_subplots(rows=nrows, cols=ncols, **kwargs))
        fig.update_layout(
            template=self._plotly_template(),
            width=round(self._px(w_in * 72.27)),
            height=round(self._px(h_in * 72.27)),
            margin=dict(l=self._px(5 * fs), r=self._px(1.5 * fs),
                        t=self._px(1.5 * fs), b=self._px(4 * fs)),
            # Remember the settings so to_matplotlib() can rebuild the figure
            meta={"latexfig": dict(width=width, AR=AR, subplots=[nrows, ncols],
                                   style=style, grid=grid, minor=minor,
                                   panel_labels=panel_labels, labels={},
                                   sharex=bool(kwargs.get("shared_xaxes")),
                                   sharey=bool(kwargs.get("shared_yaxes")))},
        )

        axis_style = self._plotly_axis_style(style, grid, minor)
        fig.update_xaxes(**axis_style)
        fig.update_yaxes(**axis_style)
        if xdtick:
            fig.update_xaxes(dtick=xdtick, minor_dtick=xdtick / 2)
        if ydtick:
            fig.update_yaxes(dtick=ydtick, minor_dtick=ydtick / 2)

        if panel_labels:
            for i in range(nrows * ncols):
                sfx = self._axis_suffix(i)
                fig.add_annotation(
                    text=f"<b>({string.ascii_lowercase[i]})</b>",
                    xref=f"x{sfx} domain", yref=f"y{sfx} domain",
                    x=0.02, y=0.95, xanchor="left", yanchor="top",
                    showarrow=False, font=dict(size=self._px(fs)),
                )

        return fig

    def set_labels(self, fig, xlabel=None, ylabel=None, ax=0, x_html=None, y_html=None):
        """Set axis labels on subplot `ax` of an interactive figure.

        xlabel/ylabel are used in the PDF (mathtext/LaTeX allowed, e.g. r"$t$ (s)").
        x_html/y_html are optional on-screen versions (e.g. "<i>t</i> (s)");
        if omitted the PDF label is shown on screen as-is.
        """
        sfx = self._axis_suffix(ax)
        meta = dict(fig.layout.meta or {})
        lf = dict(meta.get("latexfig", {}))
        labels = dict(lf.get("labels", {}))
        old = labels.get(str(ax), [None, None])
        labels[str(ax)] = [xlabel if xlabel is not None else old[0],
                           ylabel if ylabel is not None else old[1]]
        lf["labels"] = labels
        meta["latexfig"] = lf

        update = {"meta": meta}
        if xlabel is not None:
            update[f"xaxis{sfx}"] = {"title": {"text": x_html or xlabel}}
        if ylabel is not None:
            update[f"yaxis{sfx}"] = {"title": {"text": y_html or ylabel}}
        fig.update_layout(update)

    def _trace_color(self, fig, i):
        """Colour Plotly uses for trace i (explicit colour, else the colorway)."""
        tr = fig.data[i]
        if isinstance(tr.line.color, str):
            return tr.line.color
        colorway = list(fig.layout.colorway
                        or fig.layout.template.layout.colorway
                        or plt.rcParams["axes.prop_cycle"].by_key()["color"])
        return colorway[i % len(colorway)]

    def to_matplotlib(self, fig):
        """Rebuild the current state of a Plotly figure with create().

        Converts scatter traces (lines/markers, colour, dash, width, names),
        axis labels, ranges (including zoom done in the widget), log axes and
        fixed tick spacing. Hover text, the cursor and other trace types are ignored.
        Returns (mpl_fig, axes).
        """
        meta = (fig.layout.meta or {}).get("latexfig", {})
        nrows, ncols = meta.get("subplots", (1, 1))
        mfig, axes = self.create(
            width=meta.get("width", 1.0), AR=meta.get("AR", 0.62),
            subplots=(nrows, ncols), style=meta.get("style", "default"),
            grid=meta.get("grid", False), minor=meta.get("minor", True),
            panel_labels=meta.get("panel_labels", False),
            sharex=meta.get("sharex", False), sharey=meta.get("sharey", False),
        )
        labels = meta.get("labels", {})

        dash_map = {"solid": "-", "dash": "--", "dot": ":", "dashdot": "-.",
                    "longdash": (0, (8, 3)), "longdashdot": (0, (8, 3, 1, 3))}
        to_pt = PX_PER_PT * self.screen_scale

        n_named = 0
        for i, tr in enumerate(fig.data):
            if tr.meta == CURSOR_TAG:
                continue
            if tr.type != "scatter":
                warnings.warn(f"Trace {i} ({tr.type}) is not converted to matplotlib.")
                continue

            ax = axes[self._axis_index(tr.xaxis)]
            y = np.asarray(tr.y)
            x = np.asarray(tr.x) if tr.x is not None else np.arange(len(y))
            mode = tr.mode or ("lines" if len(y) >= 20 else "lines+markers")

            kw = dict(color=self._trace_color(fig, i))
            kw["linestyle"] = dash_map.get(tr.line.dash or "solid", "-") if "lines" in mode else "none"
            if "markers" in mode:
                kw["marker"] = "o"
                if isinstance(tr.marker.color, str):
                    kw["markerfacecolor"] = kw["markeredgecolor"] = tr.marker.color
            if tr.line.width is not None:
                kw["linewidth"] = tr.line.width / to_pt
            if tr.marker.size is not None and np.isscalar(tr.marker.size):
                kw["markersize"] = tr.marker.size / to_pt
            if tr.name and tr.showlegend is not False:
                kw["label"] = tr.name
                n_named += 1

            ax.plot(x, y, **kw)

        show_legend = fig.layout.showlegend
        if show_legend is None:
            show_legend = n_named > 1

        for k, ax in enumerate(axes):
            sfx = self._axis_suffix(k)
            for j, letter in enumerate("xy"):
                lay = fig.layout[f"{letter}axis{sfx}"]

                label = labels.get(str(k), [None, None])[j] or lay.title.text
                if label:
                    getattr(ax, f"set_{letter}label")(label)

                log = lay.type == "log"
                if log:
                    getattr(ax, f"set_{letter}scale")("log")

                if lay.range is not None and None not in lay.range:
                    lo, hi = lay.range
                    if log:
                        lo, hi = 10 ** lo, 10 ** hi
                    getattr(ax, f"set_{letter}lim")(lo, hi)

                if isinstance(lay.dtick, (int, float)) and not log:
                    getattr(ax, f"{letter}axis").set_major_locator(MultipleLocator(lay.dtick))

            if show_legend and ax.get_legend_handles_labels()[1]:
                ax.legend()

        return mfig, axes

    def _add_cursor(self, fig, readout):
        """Vertical line on every subplot + highlighted points, following the mouse.

        Returns move(x0), which places the cursor at x0 (or does nothing for None).
        """
        meta = (fig.layout.meta or {}).get("latexfig", {})
        nrows, ncols = meta.get("subplots", (1, 1))
        n_axes = nrows * ncols

        # Remove helpers from an earlier interactive() call on the same figure
        fig.data = tuple(t for t in fig.data if t.meta != CURSOR_TAG)
        user = [(i, t) for i, t in enumerate(fig.data) if t.type == "scatter"]

        for k in range(n_axes):
            sfx = self._axis_suffix(k)
            fig.add_scatter(
                x=[], y=[], mode="markers", xaxis=f"x{sfx}", yaxis=f"y{sfx}",
                meta=CURSOR_TAG, showlegend=False, hoverinfo="skip",
                marker=dict(size=self._px(5), color="white", line=dict(width=self._px(1.2))),
            )
        cursor_traces = fig.data[-n_axes:]
        state = {"x": None}

        def move(x0):
            if x0 is None:
                return
            state["x"] = x0

            shapes = [s for s in fig.layout.shapes if s.name != CURSOR_TAG]
            for k in range(n_axes):
                sfx = self._axis_suffix(k)
                shapes.append(dict(
                    type="line", name=CURSOR_TAG, layer="below",
                    xref=f"x{sfx}", yref=f"y{sfx} domain", x0=x0, x1=x0, y0=0, y1=1,
                    line=dict(color="rgba(0,0,0,0.45)", width=self._px(0.8), dash="dash"),
                ))

            xs, ys, cs = ([[] for _ in range(n_axes)] for _ in range(3))
            rows = []
            for i, tr in user:
                if tr.y is None or tr.visible in (False, "legendonly"):
                    continue
                y = np.asarray(tr.y, dtype=float)
                x = np.asarray(tr.x, dtype=float) if tr.x is not None else np.arange(len(y))
                if len(x) == 0 or not (np.nanmin(x) <= x0 <= np.nanmax(x)):
                    continue
                j = int(np.nanargmin(np.abs(x - x0)))   # nearest data point
                k = self._axis_index(tr.xaxis)
                color = self._trace_color(fig, i)
                xs[k].append(x[j]); ys[k].append(y[j]); cs[k].append(color)
                name = tr.name or f"trace {i}"
                rows.append(f'<span style="color:{color}">&#9679;</span> {name}: {y[j]:.4g}')

            with fig.batch_update():
                fig.layout.shapes = shapes
                for k, ct in enumerate(cursor_traces):
                    ct.x, ct.y = xs[k], ys[k]
                    ct.marker.line.color = cs[k]

            readout.value = (f"<b>x</b> = {x0:.4g} &nbsp;&nbsp; "
                             + " &nbsp;&nbsp; ".join(rows))

        def on_hover(trace, points, hover_state):
            if points.xs:
                move(points.xs[0])

        for _, tr in user:
            tr.on_hover(on_hover)

        return lambda: move(state["x"])

    def interactive(self, fig, params, update, filename="figure", dir="figures",
                    save_params=True, cursor=True, slider_width="400px"):
        r"""Attach controls to an interactive figure and return the widget to display.

        - params: {name: config dict} or {name: any ipywidget}. A dict creates a
          FloatSlider, e.g. dict(value=1, min=0, max=5, step=0.1, label=r"$\kappa$").
          `label` (or `description`) may contain LaTeX between $...$.
        - update: function update(fig, **values) that changes the traces. It runs
          inside fig.batch_update(), so several traces redraw at once.
        - cursor: vertical line through all subplots with the nearest point of
          every line highlighted, plus a readout of the values below the figure.
        - slider_width: width of every control; labels are aligned in their own column.
        - A "Save PDF" button exports the current state via to_matplotlib() and save();
          with save_params=True the control values are written next to it as JSON.
        """
        import ipywidgets as widgets

        controls, grid_items = {}, []
        for name, cfg in params.items():
            if isinstance(cfg, widgets.Widget):
                w = cfg
                label = getattr(w, "description", "") or name
                if hasattr(w, "description"):
                    w.description = ""
            else:
                opts = dict(continuous_update=True, readout_format=".3g")
                opts.update(cfg)
                label = opts.pop("label", None) or opts.pop("description", None) or name
                opts.pop("description", None)
                w = widgets.FloatSlider(**opts)
            if hasattr(w.style, "description_width"):
                w.style.description_width = "0px"
            w.layout.width = "100%"
            controls[name] = w
            grid_items += [widgets.HTMLMath(value=label), w]

        grid = widgets.GridBox(grid_items, layout=widgets.Layout(
            grid_template_columns=f"max-content {slider_width}",
            align_items="center", grid_column_gap="12px", grid_row_gap="2px"))
        grid.add_class("lf-controls")

        readout = widgets.HTML()
        refresh_cursor = self._add_cursor(fig, readout) if cursor else (lambda: None)

        def values():
            return {n: w.value for n, w in controls.items()}

        def redraw(change=None):
            with fig.batch_update():
                update(fig, **values())
            refresh_cursor()   # keep highlighted points on the new curves

        for w in controls.values():
            w.observe(redraw, names="value")
        redraw()

        name_box = widgets.Text(value=filename, description="File:",
                                layout=widgets.Layout(width="260px"))
        save_button = widgets.Button(description="Save PDF", icon="save")
        status = widgets.Label()

        def on_save(_):
            try:
                mfig, _ = self.to_matplotlib(fig)
                path = self.save(mfig, name_box.value, dir)
                plt.close(mfig)
                if save_params:
                    with open(os.path.splitext(path)[0] + ".json", "w") as f:
                        json.dump(values(), f, indent=2, default=str)
                status.value = f"Saved {path}"
            except Exception as e:  # show errors in the widget instead of losing them
                status.value = f"Error: {e}"

        save_button.on_click(on_save)

        return widgets.VBox([
            widgets.HTML(CONTROLS_CSS),
            grid,
            widgets.HBox([name_box, save_button, status]),
            fig,
            readout,
        ])