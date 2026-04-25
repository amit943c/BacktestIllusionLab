"""Publication-quality chart styling configuration."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt


# Color palette — muted professional tones
COLORS = {
    "primary": "#2C3E50",
    "secondary": "#E74C3C",
    "accent": "#3498DB",
    "success": "#27AE60",
    "warning": "#F39C12",
    "muted": "#95A5A6",
    "dark": "#1A1A2E",
    "light_bg": "#FAFAFA",
    "grid": "#E0E0E0",
    "text": "#333333",
}

PALETTE = [
    "#2C3E50", "#E74C3C", "#3498DB", "#27AE60", "#F39C12",
    "#8E44AD", "#1ABC9C", "#D35400", "#2980B9", "#C0392B",
]


def apply_publication_style() -> None:
    """Apply a clean, publication-ready matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": COLORS["primary"],
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.labelsize": 11,
        "axes.labelweight": "medium",
        "axes.labelpad": 8,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.5,
        "grid.alpha": 0.7,
        "lines.linewidth": 1.5,
        "lines.antialiased": True,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 9,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": COLORS["grid"],
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    })


def get_color(idx: int) -> str:
    """Return a color from the palette by index (wraps around)."""
    return PALETTE[idx % len(PALETTE)]
