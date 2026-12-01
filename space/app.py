"""KhichdiBench leaderboard (Hugging Face Space).

Reads results/all.json from the GitHub repo, which the evaluation workflow updates after every
run, so this Space never needs redeploying for new scores. Falls back to the bundled copy.
"""

from __future__ import annotations

import html
import json
import time
import urllib.request
from pathlib import Path

import gradio as gr
import pandas as pd

REPO = "https://github.com/codewithcid/khichdibench"
DATA_URL = "https://raw.githubusercontent.com/codewithcid/khichdibench/main/results/all.json"
REQUEST_URL = f"{REPO}/issues/new?template=model-request.yml"
TTL = 600
SHORT = {"comi-lingua/mt-en": "Hinglish → English",
         "comi-lingua/mt-romanized": "Romanized Hindi",
         "tanglish-sts": "Tanglish similarity"}

_cache: dict = {"t": 0.0, "data": None}


def load() -> dict:
    if _cache["data"] and time.time() - _cache["t"] < TTL:
        return _cache["data"]
    try:
        with urllib.request.urlopen(DATA_URL, timeout=10) as r:
            data = json.load(r)
    except Exception:
        data = _cache["data"] or json.loads(
            (Path(__file__).parent / "all.json").read_text(encoding="utf-8"))
    _cache.update(t=time.time(), data=data)
    return data


def size_bucket(params: int | None) -> str:
    if not params:
        return "unknown"
    b = params / 1e9
    return "< 1B" if b < 1 else "1-2B" if b < 2 else "2-4B" if b < 4 else "4B+"


def table(data: dict, query: str = "", size: str = "All sizes") -> pd.DataFrame:
    rows = []
    for rank, m in enumerate(data["models"], 1):
        if query and query.lower() not in m["model"].lower():
            continue
        if size != "All sizes" and size_bucket(m.get("params")) != size:
            continue
        row = {"#": rank,
               "Model": f"[{m['model']}](https://huggingface.co/{m['model']})",
               "Avg": round(m["avg"], 1) if m.get("avg") is not None else None}
        for t in data["core_tasks"]:
            v = m["tasks"].get(t)
            row[SHORT.get(t, t)] = round(v["score"], 1) if v else None
        row["Params (B)"] = round(m["params"] / 1e9, 2) if m.get("params") else None
        row["Run on"] = m.get("run_on", "")
        row["Evaluated"] = m.get("date", "")
        rows.append(row)
    return pd.DataFrame(rows)


def styled(df: pd.DataFrame):
    """One decimal everywhere; the grid still sorts on the underlying numbers."""
    if df.empty:
        return df
    fmt = {c: "{:.1f}" for c in df.columns if c not in ("#", "Model", "Params (B)", "Run on",
                                                        "Evaluated")}
    fmt["Params (B)"] = "{:.2f}"
    return df.style.format(fmt, na_rep="—")


def stats_html(data: dict) -> str:
    models = data["models"]
    best = models[0] if models else None
    rom = "comi-lingua/mt-romanized"
    rom_best = max((m["tasks"][rom]["score"] for m in models if rom in m["tasks"]), default=0)

    def tile(value: str, label: str, note: str = "") -> str:
        return (f'<div class="kb-tile"><div class="kb-tile-value">{value}</div>'
                f'<div class="kb-tile-label">{label}</div>'
                + (f'<div class="kb-tile-note">{note}</div>' if note else "") + "</div>")

    return '<div class="kb-tiles">' + "".join([
        tile(str(len(models)), "models evaluated"),
        tile(f"{best['avg']:.1f}" if best and best.get("avg") is not None else "—",
             "best average score", html.escape(best["model"]) if best else ""),
        tile(f"{rom_best:.1f}", "best score at writing Hindi in Roman script",
             "out of 100. Most models answer in Devanagari instead"),
    ]) + "</div>"


def mixing_chart(data: dict, task: str = "comi-lingua/mt-en") -> str:
    """Dot plot: one row per model, one dot per code-mixing level (ordinal blue ramp)."""
    buckets = [b for b, _, _ in data["cmi_buckets"]]
    rows = [(m["model"], m["tasks"].get(task, {}).get("by_cmi", {})) for m in data["models"]]
    rows = [(name, by) for name, by in rows if by]
    if not rows:
        return "<p>No breakdown available yet.</p>"
    lo = min(v for _, by in rows for v in by.values())
    hi = max(v for _, by in rows for v in by.values())
    lo, hi = max(0, (int(lo) // 10) * 10), min(100, (int(hi) // 10 + 1) * 10)
    label_w, plot_w, row_h, top = 260, 440, 30, 34
    width, height = label_w + plot_w + 24, top + row_h * len(rows) + 26

    def x(v: float) -> float:
        return label_w + (v - lo) / (hi - lo) * plot_w

    out = [f'<svg class="kb-viz" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="{html.escape(SHORT.get(task, task))} score by amount of code-mixing">']
    for t in range(lo, hi + 1, 10):
        out.append(f'<line class="kb-grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" '
                   f'y2="{height - 22}"/><text class="kb-tick" x="{x(t):.1f}" '
                   f'y="{height - 6}" text-anchor="middle">{t}</text>')
    for i, (name, by) in enumerate(rows):
        y = top + i * row_h + row_h / 2
        vals = [by[b] for b in buckets if b in by]
        out.append(f'<text class="kb-label" x="{label_w - 12}" y="{y + 4:.1f}" '
                   f'text-anchor="end">{html.escape(name)}</text>')
        if len(vals) > 1:
            out.append(f'<line class="kb-span" x1="{x(min(vals)):.1f}" x2="{x(max(vals)):.1f}" '
                       f'y1="{y:.1f}" y2="{y:.1f}"/>')
        for b in buckets:
            if b in by:
                out.append(f'<circle class="kb-dot kb-{b}" cx="{x(by[b]):.1f}" cy="{y:.1f}" '
                           f'r="6"><title>{html.escape(name)}: {b} mixing, chrF++ '
                           f'{by[b]:.1f}</title></circle>')
    out.append("</svg>")
    legend = "".join(f'<span class="kb-key"><svg width="12" height="12"><circle '
                     f'class="kb-dot kb-{b}" cx="6" cy="6" r="5"/></svg>{b}</span>'
                     for b in buckets)
    return (f'<div class="kb-chart"><div class="kb-legend">{legend}'
            f'<span class="kb-axis-note">chrF++ (higher is better)</span></div>'
            + "".join(out) + "</div>")


CSS = """
.kb-table { --font-mono: var(--font); }
.kb-table td, .kb-table th { font-variant-numeric: tabular-nums; }
.kb-hero h1 { font-size: 2rem; margin: 0 0 .25rem; }
.kb-hero p { margin: .25rem 0; color: var(--body-text-color-subdued); max-width: 52rem; }
.kb-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 12px; margin: 8px 0 4px; }
.kb-tile { border: 1px solid var(--border-color-primary); border-radius: 10px;
  padding: 14px 16px; background: var(--block-background-fill); }
.kb-tile-value { font-size: 1.9rem; font-weight: 650; line-height: 1.1;
  color: var(--body-text-color); }
.kb-tile-label { color: var(--body-text-color); margin-top: 4px; }
.kb-tile-note { color: var(--body-text-color-subdued); font-size: .85rem; margin-top: 2px;
  overflow-wrap: anywhere; }
.kb-chart { --kb-none: #84b9f3; --kb-light: #257de0; --kb-heavy: #0f4a96;
  --kb-grid: #e7e7e7; --kb-ink: var(--body-text-color);
  --kb-ink-2: var(--body-text-color-subdued); max-width: 760px; }
.dark .kb-chart { --kb-none: #1757ac; --kb-light: #338ced; --kb-heavy: #9dc8f7;
  --kb-grid: #303030; }
.kb-viz { width: 100%; height: auto; font: 13px system-ui, -apple-system, "Segoe UI", sans-serif; }
.kb-grid { stroke: var(--kb-grid); stroke-width: 1; }
.kb-tick { fill: var(--kb-ink-2); font-variant-numeric: tabular-nums; }
.kb-label { fill: var(--kb-ink); }
.kb-span { stroke: var(--kb-ink-2); stroke-width: 2; stroke-linecap: round; opacity: .45; }
.kb-dot { stroke: var(--block-background-fill, #fff); stroke-width: 2; }
.kb-dot:hover { r: 8; }
.kb-none { fill: var(--kb-none); } .kb-light { fill: var(--kb-light); }
.kb-heavy { fill: var(--kb-heavy); }
.kb-legend { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin: 4px 0 6px;
  color: var(--kb-ink-2); font-size: .9rem; }
.kb-key { display: inline-flex; gap: 6px; align-items: center; color: var(--kb-ink); }
.kb-axis-note { margin-left: auto; }
"""

INTRO = f"""
<div class="kb-hero">
<h1>KhichdiBench 🍲</h1>
<p><b>How well do language models understand the way India actually types?</b>
Hindi, Tamil, Malayalam and a dozen other languages mixed with English, often in Roman
script. Scores are 0-100; higher is better.</p>
<p><a href="{REPO}">GitHub</a> · <a href="{REQUEST_URL}">Request a model</a> ·
<a href="{REPO}/blob/main/cases/README.md">Contribute test cases</a></p>
</div>
"""

ABOUT = f"""
### How models are scored

Zero-shot, greedy decoding, one user message per case, the same 300 cases per task for every
model (a fixed hash-ordered sample). Reasoning blocks are stripped before scoring.

| Task | What the model does | Metric | Data |
|---|---|---|---|
| Hinglish → English | Translate Devanagari + Latin Hinglish into English | chrF++ | COMI-LINGUA (CC-BY-4.0) |
| Romanized Hindi | Rewrite a Hinglish sentence in Roman-script Hindi, WhatsApp style | chrF++ | COMI-LINGUA (CC-BY-4.0) |
| Tanglish similarity | Rate the meaning similarity of two Tanglish sentences, 0-5 | Spearman × 100 | TanglishSTS (CC-BY-4.0) |

**Run on** says where each model ran: the baselines on a laptop GPU in fp16, requested models
on GitHub's free CPU runners (fp32 up to 2.6B parameters, bf16 above). Greedy decoding gives
near-identical results across the two.

**Code-mixing level** comes from the Code-Mixing Index (Das & Gambäck, 2014), computed with
script as a proxy for language after removing parenthesised glosses: *none* means a
single-language sentence, *heavy* means CMI ≥ 17.

### Add a model

Open models up to 3.2B parameters (ungated, safetensors, with a chat template, no
`trust_remote_code`) are evaluated automatically: [request one]({REQUEST_URL}). For bigger or
API models, run `khichdi run` and open a pull request with the result. See the
[README]({REPO}#quickstart).

### Cite

See [CITATION.cff]({REPO}/blob/main/CITATION.cff). Code: Apache-2.0. Community cases: CC-BY-4.0.
"""


def build() -> gr.Blocks:
    data = load()
    sizes = ["All sizes", "< 1B", "1-2B", "2-4B", "4B+"]
    with gr.Blocks(title="KhichdiBench leaderboard") as demo:
        gr.HTML(INTRO)
        stats = gr.HTML(stats_html(data))
        with gr.Tabs():
            with gr.Tab("Leaderboard"):
                with gr.Row():
                    query = gr.Textbox(placeholder="Search models", show_label=False,
                                       scale=3)
                    size = gr.Dropdown(sizes, value="All sizes", show_label=False, scale=1)
                df = table(data)
                types = ["number", "markdown"] + ["number"] * (len(df.columns) - 2)
                grid = gr.Dataframe(styled(df), elem_classes=["kb-table"], datatype=types,
                                    interactive=False, wrap=True)
                gr.Markdown("Avg = mean of the three task scores. A score of 0.0 on Tanglish "
                            "similarity usually means the model gave every pair the same rating.")
            with gr.Tab("By code-mixing level"):
                gr.Markdown("**Hinglish → English translation, split by how mixed the input "
                            "is.** Every model scores lower on mixed sentences than on "
                            "single-language ones. Hover a dot for its value.")
                chart = gr.HTML(mixing_chart(data))
            with gr.Tab("About"):
                gr.Markdown(ABOUT)

        def refresh(q: str, s: str):
            d = load()
            return styled(table(d, q, s)), stats_html(d), mixing_chart(d)

        query.change(refresh, [query, size], [grid, stats, chart])
        size.change(refresh, [query, size], [grid, stats, chart])
        demo.load(refresh, [query, size], [grid, stats, chart])
    return demo


demo = build()

if __name__ == "__main__":
    demo.launch(css=CSS, theme=gr.themes.Soft(
        primary_hue="amber",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]))
