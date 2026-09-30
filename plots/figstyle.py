"""Shared look for the paper figures.

Every script that makes a figure the paper includes imports this module.

Conventions:
  - Text is set by LaTeX (text.usetex) in Linux Libertine, the body font,
    so every font in the PDFs is Type 1. Axis labels 7 pt, ticks and
    legends 6.5 pt, annotations 6 pt; figures are drawn at the printed
    width (acmart sigconf: column 241.1 pt, text 506.3 pt).
  - Each implementation has one color and one marker in every figure.
    GPU-submitted paths use filled markers and CPU proxies hollow ones.
    A library keeps its marker shape on both sides (mini-*: circle,
    NVSHMEM: triangle, NCCL: square). Line style is left free for a
    figure-local meaning (platform, shared queue), which the caption states.
  - Colors start from Figure 1 (GPU-NIC.pdf): its blue, terracotta and
    teal. The rest were chosen so every pair stays apart under simulated
    protanopia and deuteranopia (Machado 2009, min Delta E 7.7 in OKLab
    x100). In grayscale some colors meet; the markers carry identity there.
  - Series that are not implementations (traffic roles, transports) use
    the Figure 1 diagram colors in COND order.
  - Axis labels give the quantity and unit only; statistics (p50),
    payload, platform and configuration go in the caption.
  - Repeats: median line, min..max as a shaded band or error bar.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "paper"

W1 = 3.337  # \columnwidth, inches
W2 = 7.005  # \textwidth, inches

INK = "#1f2933"    # Figure 1 text ink
INK2 = "#44546a"   # Figure 1 secondary ink
MUTED = "#8a949c"  # Figure 1 grey stroke
GRID = "#e3e6e8"

# key: (legend label, color, marker, filled)
E = {
    "minigda":   ("mini-gda",       "#2f6db5", "o", True),
    "ibgda":     ("NVSHMEM IBGDA",  "#a966e0", "^", True),
    "gdaki":     ("NCCL GDAKI",     "#118a6e", "s", True),
    "deepep":    ("DeepEP",         "#2b3440", "v", True),
    "mproxy":    ("mini-proxy",     "#c8502a", "o", False),
    "ibrc":      ("NVSHMEM IBRC",   "#7e3179", "^", False),
    "ginproxy":  ("NCCL GIN Proxy", "#3facbd", "s", False),
    "ucclep":    ("UCCL-EP",        "#b09c11", "D", False),
    "mscclpp":   ("MSCCL++",        "#7d460b", "p", False),
    "fabriclib": ("fabric-lib",     "#e0508a", "h", False),
}
GPU = ["minigda", "ibgda", "gdaki"]
PROXY = ["mproxy", "ibrc", "ginproxy", "ucclep", "mscclpp", "fabriclib"]

# Figure 1 stroke colors, for series that are not implementations.
COND = ["#2f6db5", "#c24b2f", "#17867e", "#7b5db4", INK2]

DASHED = (0, (3.2, 1.6))
DOTTED = (0, (1, 1.4))

# Plot font, matching the paper's body font. "libertine" matches the
# acmart build. Set FONT = "times" for a Times-based template and rerun
# the plots/paper scripts.
FONT = "libertine"
FONTS = {
    "libertine": r"\usepackage[type1]{libertine}",
    "times": r"\usepackage{newtxtext}",
}
PREAMBLE = (r"\usepackage[T1]{fontenc}" + FONTS[FONT] +
            r"\usepackage{textcomp}\usepackage[italic]{mathastext}")

RC = {
    "text.usetex": True,
    "text.latex.preamble": PREAMBLE,
    "font.family": "serif",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "axes.labelpad": 2.0,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.6,
    "lines.markeredgewidth": 0.8,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.25,
    "hatch.linewidth": 0.5,
    "figure.constrained_layout.use": False,
    "savefig.dpi": 300,
}


def setup():
    mpl.rcdefaults()
    mpl.rcParams.update(RC)


def color(key):
    return E[key][1]


def label(key):
    return E[key][0]


def tint(c, f):
    """Mix color c with white; f=1 keeps c, f=0 gives white."""
    r, g, b = to_rgb(c)
    return (1 - f + f * r, 1 - f + f * g, 1 - f + f * b)


def mstyle(key, **kw):
    """plot() keywords for an implementation: color, marker, fill, label."""
    lab, c, m, filled = E[key]
    out = dict(color=c, marker=m, label=lab, mec=c,
               mfc=c if filled else "white")
    out.update(kw)
    return out


def band(ax, x, lo, hi, c, alpha=0.16):
    """Min..max over repeats as a shaded band."""
    ax.fill_between(x, lo, hi, color=c, alpha=alpha, lw=0, zorder=1)


def tag(ax, text):
    """Panel tag, left-aligned above the axes."""
    ax.set_title(r"\textbf{%s}" % text, loc="left", pad=3)


def us(text="Latency"):
    return r"%s (\textmu s)" % text


def log_ticks(axis, ticks, labels=None):
    """Fixed major ticks with plain labels and no minor ticks."""
    axis.set_ticks(ticks, labels=labels or [f"{t:g}" for t in ticks])
    axis.set_minor_locator(mpl.ticker.NullLocator())


def size_ticks(axis, sizes):
    """Message-size ticks labeled 8 B, 2 KiB, 1 MiB."""
    def fmt(b):
        b = int(b)
        if b < 1024:
            return f"{b} B"
        if b < 1024 ** 2:
            return f"{b / 1024:g} KiB"
        return f"{b / 1024 ** 2:g} MiB"
    log_ticks(axis, sizes, [fmt(s) for s in sizes])


def save(fig, name, out=OUT):
    """Write name.pdf (Type 1 fonts) and a 300 dpi name.png preview."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    fig.savefig(out / f"{name}.png", facecolor="white", dpi=300)
    plt.close(fig)
    print(f"wrote {name}.pdf/.png")
