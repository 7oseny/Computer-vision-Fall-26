"""Helpers for building the report: HTML tables from DataFrames, page style, PDF export via Edge."""
from __future__ import annotations

import html
import subprocess
from pathlib import Path

import pandas as pd

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
:root { --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --rule:#e1e0d9; --accent:#2a78d6; --wash:#f4f3ef; }
html { background:#ffffff; }
body { font-family: "Segoe UI", system-ui, sans-serif; font-size: 10pt; line-height: 1.42; color: var(--ink);
       background:#ffffff; margin: 0; }
h1 { font-size: 20pt; margin: 0 0 4pt 0; line-height:1.15; }
h2 { font-size: 14pt; margin: 18pt 0 6pt 0; padding-top: 4pt; border-top: 1.5pt solid var(--ink); break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt 0; break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: left; }
.sub { color: var(--ink2); margin-bottom: 10pt; }
.page-break { break-before: page; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 4pt 0; font-size: 8.4pt; break-inside: avoid; }
th { text-align: left; font-weight: 600; border-bottom: 1pt solid var(--ink); padding: 2.5pt 4pt; vertical-align: bottom; }
td { border-bottom: 0.5pt solid var(--rule); padding: 2.2pt 4pt; font-variant-numeric: tabular-nums; vertical-align: top; }
td.num, th.num { text-align: right; }
tr.hl td { background: var(--wash); font-weight: 600; }
.caption { font-size: 8.6pt; color: var(--ink2); margin: 2pt 0 10pt 0; }
.caption b { color: var(--ink); }
figure { margin: 6pt 0 4pt 0; break-inside: avoid; }
figure img { width: 100%; display: block; }
figure.half img { width: 62%; margin: 0 auto; }
.kpis { display: flex; gap: 8pt; margin: 8pt 0 10pt 0; }
.kpi { flex: 1; border: 0.75pt solid var(--rule); border-radius: 4pt; padding: 6pt 8pt; }
.kpi .v { font-size: 17pt; font-weight: 600; line-height: 1.1; }
.kpi .l { font-size: 8pt; color: var(--ink2); }
.note { border-left: 2.5pt solid var(--accent); padding: 3pt 0 3pt 8pt; margin: 6pt 0 8pt 0; background: #f7f9fd; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: var(--wash); padding: 0 2pt; border-radius: 2pt; }
pre { font-family: Consolas, monospace; font-size: 7.8pt; background: var(--wash); padding: 6pt; border-radius: 3pt;
      white-space: pre-wrap; break-inside: avoid; margin: 4pt 0 8pt 0; }
ul { margin: 0 0 6pt 16pt; padding: 0; } li { margin-bottom: 2pt; }
.small { font-size: 8.4pt; color: var(--ink2); }
"""


def fmt(v, digits=3, pct=False):
    if isinstance(v, (float, int)) and not isinstance(v, bool):
        if pd.isna(v):
            return ""
        if pct:
            return f"{100 * v:.1f}%"
        if isinstance(v, int) or float(v).is_integer():
            return f"{int(v):,}"
        return f"{v:.{digits}f}"
    return html.escape(str(v))


def table(df: pd.DataFrame, pct_cols=(), digits=None, highlight=None, rename=None) -> str:
    """Render a DataFrame. pct_cols are shown as percentages; highlight(row) -> bool marks a row."""
    digits = digits or {}
    rename = rename or {}
    cols = list(df.columns)
    head = "".join(f'<th class="{"num" if pd.api.types.is_numeric_dtype(df[c]) else ""}">'
                   f'{html.escape(rename.get(c, c))}</th>' for c in cols)
    rows = []
    for _, r in df.iterrows():
        cls = ' class="hl"' if highlight is not None and highlight(r) else ""
        cells = []
        for c in cols:
            num = pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
            v = r[c]
            if isinstance(v, (bool,)) or pd.api.types.is_bool_dtype(df[c]):
                v = "yes" if v else ""
            cells.append(f'<td class="{"num" if num else ""}">{fmt(v, digits.get(c, 3), c in pct_cols)}</td>')
        rows.append(f"<tr{cls}>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def figure(path: str, caption: str, half: bool = False) -> str:
    return (f'<figure class="{"half" if half else ""}"><img src="{path}"></figure>'
            f'<div class="caption">{caption}</div>')


def to_pdf(html_path: Path, pdf_path: Path, profile_dir: Path) -> None:
    import time
    url = "file:///" + str(html_path.resolve()).replace("\\", "/")
    pdf_path.unlink(missing_ok=True)
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={profile_dir}", f"--print-to-pdf={pdf_path}", url],
                   check=True, timeout=180)
    for _ in range(120):                    # Edge may finish writing after the launcher returns
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            size = pdf_path.stat().st_size
            time.sleep(1)
            if pdf_path.stat().st_size == size:
                return
        time.sleep(0.5)
    raise RuntimeError(f"Edge did not write {pdf_path}")


SWIN_SVG = """
<svg viewBox="0 0 760 270" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, sans-serif" font-size="10">
  <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
    <path d="M0,0 L10,5 L0,10 z" fill="#52514e"/></marker></defs>
  <style>
    .fz { fill:#e6f0fc; stroke:#2a78d6; stroke-width:1.2; }
    .our { fill:#fdebe3; stroke:#eb6834; stroke-width:1.2; }
    .gone { fill:#f4f3ef; stroke:#898781; stroke-width:1; stroke-dasharray:4 3; }
    .t { fill:#0b0b0b; font-weight:600; } .s { fill:#52514e; font-size:9px; }
    .a { stroke:#52514e; stroke-width:1.2; fill:none; marker-end:url(#ar); }
  </style>
  <!-- row 1 -->
  <rect x="5" y="20" width="88" height="62" rx="4" class="our"/>
  <text x="49" y="42" text-anchor="middle" class="t">Input image</text>
  <text x="49" y="57" text-anchor="middle" class="s">224x224x3, ImageNet</text>
  <text x="49" y="69" text-anchor="middle" class="s">mean/std normalised</text>
  <path d="M93,51 L113,51" class="a"/>
  <rect x="115" y="20" width="118" height="62" rx="4" class="fz"/>
  <text x="174" y="38" text-anchor="middle" class="t">Patch partition +</text>
  <text x="174" y="51" text-anchor="middle" class="t">linear embedding</text>
  <text x="174" y="66" text-anchor="middle" class="s">4x4 patches -> 56x56x96</text>
  <path d="M233,51 L253,51" class="a"/>
  <rect x="255" y="20" width="118" height="62" rx="4" class="fz"/>
  <text x="314" y="38" text-anchor="middle" class="t">Stage 1</text>
  <text x="314" y="53" text-anchor="middle" class="s">2 Swin blocks, 3 heads</text>
  <text x="314" y="66" text-anchor="middle" class="s">out 56x56x96</text>
  <path d="M373,51 L393,51" class="a"/>
  <rect x="395" y="20" width="118" height="62" rx="4" class="fz"/>
  <text x="454" y="38" text-anchor="middle" class="t">Patch merging + Stage 2</text>
  <text x="454" y="53" text-anchor="middle" class="s">2 Swin blocks, 6 heads</text>
  <text x="454" y="66" text-anchor="middle" class="s">out 28x28x192</text>
  <path d="M513,51 L533,51" class="a"/>
  <rect x="535" y="20" width="118" height="62" rx="4" class="fz"/>
  <text x="594" y="38" text-anchor="middle" class="t">Patch merging + Stage 3</text>
  <text x="594" y="53" text-anchor="middle" class="s">6 Swin blocks, 12 heads</text>
  <text x="594" y="66" text-anchor="middle" class="s">out 14x14x384</text>
  <path d="M653,51 L700,51 L700,118 L654,118" class="a"/>
  <!-- row 2 (right to left) -->
  <rect x="535" y="95" width="118" height="62" rx="4" class="fz"/>
  <text x="594" y="113" text-anchor="middle" class="t">Patch merging + Stage 4</text>
  <text x="594" y="128" text-anchor="middle" class="s">2 Swin blocks, 24 heads</text>
  <text x="594" y="141" text-anchor="middle" class="s">out 7x7x768</text>
  <path d="M535,126 L515,126" class="a"/>
  <rect x="395" y="95" width="118" height="62" rx="4" class="fz"/>
  <text x="454" y="113" text-anchor="middle" class="t">LayerNorm +</text>
  <text x="454" y="126" text-anchor="middle" class="t">global average pool</text>
  <text x="454" y="141" text-anchor="middle" class="s">7x7x768 -> 768</text>
  <path d="M395,126 L375,126" class="a"/>
  <rect x="255" y="95" width="118" height="62" rx="4" class="our"/>
  <text x="314" y="113" text-anchor="middle" class="t">768-d feature vector</text>
  <text x="314" y="128" text-anchor="middle" class="s">cached once to</text>
  <text x="314" y="141" text-anchor="middle" class="s">features/backbone/*.npy</text>
  <path d="M255,126 L235,126" class="a"/>
  <rect x="115" y="95" width="118" height="62" rx="4" class="our"/>
  <text x="174" y="113" text-anchor="middle" class="t">Standardise + K-NN</text>
  <text x="174" y="128" text-anchor="middle" class="s">TRAIN statistics,</text>
  <text x="174" y="141" text-anchor="middle" class="s">our NumPy code</text>
  <path d="M115,126 L95,126" class="a"/>
  <rect x="5" y="95" width="88" height="62" rx="4" class="our"/>
  <text x="49" y="117" text-anchor="middle" class="t">Breed</text>
  <text x="49" y="132" text-anchor="middle" class="s">1 of 37</text>
  <!-- removed head -->
  <rect x="395" y="178" width="118" height="44" rx="4" class="gone"/>
  <text x="454" y="196" text-anchor="middle" class="t" fill="#898781">Linear 768 -> 1000</text>
  <text x="454" y="210" text-anchor="middle" class="s">ImageNet head: REMOVED</text>
  <path d="M454,157 L454,176" stroke="#898781" stroke-width="1" stroke-dasharray="3 3"/>
  <!-- legend -->
  <rect x="5" y="240" width="14" height="10" class="fz"/><text x="24" y="249" class="s">pretrained on ImageNet-1k, frozen (never updated)</text>
  <rect x="270" y="240" width="14" height="10" class="our"/><text x="289" y="249" class="s">our code (no learned weights)</text>
  <rect x="460" y="240" width="14" height="10" class="gone"/><text x="479" y="249" class="s">removed (num_classes=0)</text>
</svg>
"""
