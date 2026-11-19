"""Estilo único dos gráficos do relatório (paleta categórica em ordem fixa)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXTO = "#0b0b0b"
TEXTO2 = "#52514e"
SUPERFICIE = "#fcfcfb"
SEQ_AZUL = "Blues"

plt.rcParams.update({
    "figure.facecolor": SUPERFICIE,
    "axes.facecolor": SUPERFICIE,
    "axes.edgecolor": "#c9c8c2",
    "axes.labelcolor": TEXTO,
    "axes.titlecolor": TEXTO,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.color": "#e6e5e0",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(color=PALETA),
    "xtick.color": TEXTO2,
    "ytick.color": TEXTO2,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})
