"""Draws docs/rag_architecture.png and docs/judge_pipeline.png.  python scripts/diagrams.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BLUE, GREEN, ORANGE, GREY, RED = "#dbe8f7", "#dff3e3", "#fde9d2", "#eeeeee", "#f9d6d5"


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2, wrap=True)


def arrow(ax, x1, y1, x2, y2, label=None, color="#333"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2, color=color))
    if label:
        ax.text((x1 + x2) / 2 + 0.05, (y1 + y2) / 2 + 0.08, label, fontsize=7, color=color)


def rag():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.text(0.1, 5.0, "INGESTION  (POST /ingest  or  python -m rag.cli ingest corpus/)", fontsize=9, weight="bold")
    box(ax, 0.1, 3.7, 1.7, 0.9, "PDF / HTML / MD\nloaders\n(PyMuPDF, bs4)", GREY)
    box(ax, 2.2, 3.7, 1.9, 0.9, "doc_hash =\nsha256(bytes+config)\nunchanged → skip", ORANGE)
    box(ax, 4.5, 3.7, 1.9, 0.9, "token-window chunks\n200 tok, overlap 40\n(MiniLM tokenizer)", BLUE)
    box(ax, 6.8, 3.7, 1.9, 0.9, "embed\nall-MiniLM-L6-v2\n384-d, L2-normalised", BLUE)
    box(ax, 9.1, 3.4, 1.8, 1.5, "LanceDB table\n(local disk / S3)\nvector + text +\nsource, doc_type,\npage, doc_hash\n+ BM25 FTS index", GREEN)
    for x1, x2 in ((1.8, 2.2), (4.1, 4.5), (6.4, 6.8), (8.7, 9.1)):
        arrow(ax, x1, 4.15, x2, 4.15)
    ax.text(0.1, 2.85, "QUERY  (POST /query {question, k, doc_type?})", fontsize=9, weight="bold")
    box(ax, 0.1, 1.6, 1.7, 0.9, "question\n+ k + optional\nmetadata filter", GREY)
    box(ax, 2.2, 1.6, 2.2, 0.9, "dense top-N (cosine)\n+ BM25 top-N\nprefilter doc_type/source", BLUE)
    box(ax, 4.8, 1.6, 1.6, 0.9, "RRF fusion\n→ top-k", BLUE)
    box(ax, 6.8, 1.6, 1.6, 0.9, "gate: best\ncosine ≥ 0.30?", ORANGE)
    box(ax, 8.8, 1.6, 2.1, 0.9, "gpt-oss-20b: answer\nONLY from passages,\ncite [n]", GREEN)
    box(ax, 8.8, 0.15, 2.1, 0.9, "cited answer + sources\nlog: latency, chunks,\ntokens, $ (JSONL)", GREEN)
    box(ax, 4.6, 0.15, 3.0, 0.9, "NO-CONTEXT BRANCH\nreturn fixed 'not found' answer\n(no claims, no citations)", RED)
    arrow(ax, 1.8, 2.05, 2.2, 2.05)
    arrow(ax, 4.4, 2.05, 4.8, 2.05)
    arrow(ax, 6.4, 2.05, 6.8, 2.05)
    arrow(ax, 8.4, 2.05, 8.8, 2.05, "yes")
    arrow(ax, 7.6, 1.6, 6.9, 1.05, "no", "#b00")
    arrow(ax, 9.85, 1.6, 9.85, 1.05, "cites valid [n]")
    arrow(ax, 8.8, 1.75, 7.6, 0.8, "NO_ANSWER or\nno valid citation", "#b00")
    arrow(ax, 10.0, 3.4, 3.3, 2.5)
    fig.tight_layout()
    fig.savefig("docs/rag_architecture.png", dpi=170)


def judge():
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    box(ax, 0.1, 3.9, 1.9, 1.1, "test suite YAML/JSON\n{input, system_prompt,\nmodel_output?,\nexpected_output?, criteria}", GREY)
    box(ax, 0.1, 2.2, 1.9, 1.1, "generator config\n(model + prompt)\nseparate from judge;\noutputs cached", GREY)
    box(ax, 2.4, 3.9, 2.2, 1.1, "prompt builder\nv1: rubric + anchors +\nper-criterion evidence\n'length ≠ quality'", BLUE)
    box(ax, 2.4, 2.2, 2.2, 1.1, "PAIRWISE: build A|B\nAND B|A prompts\n(position-bias swap)", ORANGE)
    box(ax, 5.0, 3.0, 1.9, 1.2, "judge model call\nGemini 3.5 Flash-Lite\n(≠ generator family)\ntemp 0", BLUE)
    box(ax, 7.3, 3.9, 1.8, 1.1, "parse JSON:\ndirect → extract →\nfix commas → literal", BLUE)
    box(ax, 7.3, 2.2, 1.8, 1.1, "malformed? one\nrepair re-ask →\nelse 'invalid'\n(never a pass)", RED)
    box(ax, 9.4, 3.9, 1.5, 1.1, "per-case verdict\nscores in code:\nweighted overall\n+ pass rule", GREEN)
    box(ax, 9.4, 2.2, 1.5, 1.1, "pair verdict:\nboth orders agree\n→ winner, else tie\n+ flip rate", ORANGE)
    box(ax, 5.0, 0.3, 5.9, 1.2, "suite report: pass rate, mean scores, win rate + 95% CI, A/B winner,\n"
        "validation (agreement, kappa, retest), bias probes (padded, confident-wrong, terse)", GREEN)
    box(ax, 0.1, 0.3, 4.4, 1.2, "audit log: every prompt + raw response (calls.jsonl)\ntoken + $ counters for judge and generator", GREY)
    arrow(ax, 2.0, 4.45, 2.4, 4.45)
    arrow(ax, 2.0, 2.75, 2.4, 2.75)
    arrow(ax, 1.05, 3.9, 1.05, 3.3)
    arrow(ax, 4.6, 4.3, 5.0, 3.8)
    arrow(ax, 4.6, 2.75, 5.0, 3.3)
    arrow(ax, 6.9, 3.8, 7.3, 4.3)
    arrow(ax, 8.2, 3.9, 8.2, 3.3, "fail")
    arrow(ax, 9.1, 4.45, 9.4, 4.45, "pointwise")
    arrow(ax, 8.95, 3.9, 9.55, 3.3, "pairwise")
    arrow(ax, 9.1, 3.1, 9.45, 3.95, color="#b00")
    arrow(ax, 10.15, 2.2, 9.0, 1.5)
    arrow(ax, 10.96, 3.9, 10.96, 1.5)
    arrow(ax, 5.95, 3.0, 3.0, 1.5)
    fig.tight_layout()
    fig.savefig("docs/judge_pipeline.png", dpi=170)


if __name__ == "__main__":
    Path("docs").mkdir(exist_ok=True)
    rag()
    judge()
