"""Render captured terminal output (a text file) as a terminal-style PNG for the submission template.
python scripts/term_png.py results/evidence/query.txt docs/shot_query.png"""
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def render(src, dst, width=118):
    lines = []
    for raw in open(src, encoding="utf-8").read().splitlines():
        lines += textwrap.wrap(raw, width, replace_whitespace=False, drop_whitespace=False) or [""]
    h = 0.17 * len(lines) + 0.4
    fig = plt.figure(figsize=(11, h))
    fig.patch.set_facecolor("#1e1e1e")
    fig.text(0.01, 1 - 0.2 / h, "\n".join(lines), family="monospace", fontsize=8, color="#e6e6e6", va="top")
    fig.savefig(dst, dpi=150, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
