"""Render paired foreground AUROC changes in percentage points without plotting dependencies."""

import argparse
import csv
import math
from pathlib import Path


def render(root):
    with (root / "paired.csv").open() as f:
        data = {
            (r["category"], r["shots"], r["percent"]): tuple(
                float(r[k]) * 100 for k in ("delta", "ci_low", "ci_high")
            )
            for r in csv.DictReader(f)
            if r["layout"] == "tile" and r["mode"] == "foreground" and r["score"] == "raw"
        }
    bound = max(4, 4 * math.ceil(max(abs(x) for t in data.values() for x in t) / 4))
    colors = {"50": "#006f73", "75": "#b94c17"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="442" viewBox="0 0 920 442" font-family="sans-serif" fill="#112e42">',
        "<title>小瑕疵 AUROC 的配對差異與 95% 區間</title>",
        '<rect width="920" height="442" fill="#fafbfd"/>',
        '<text x="28" y="36" font-size="21" font-weight="bold">相同容量下，自適應分配能改善小瑕疵辨識嗎？</text>',
        '<text x="28" y="66" font-size="15">前景評分 · 原始分數 · 小瑕疵 AUROC 差值（百分點）與 95% 配對區間</text>',
    ]
    for j, pct in enumerate(colors):
        x = 661 + 116 * j
        svg.append(
            f'<circle cx="{x}" cy="32" r="6" fill="{colors[pct]}"/><text x="{x + 12}" y="37" font-size="15">保留 {pct}%</text>'
        )
    for j, (category, title) in enumerate((("screw", "螺絲"), ("capsule", "膠囊"))):
        center = 291 + j * 421
        svg.append(
            f'<text x="{center}" y="108" text-anchor="middle" font-weight="bold" font-size="18">{title}</text>'
        )
        for value in range(-bound, bound + 1, 4):
            x = center + value * 182 / bound
            label = f"+{value}" if value > 0 else str(value)
            stroke = "#667a8e" if value == 0 else "#d9e2ea"
            svg.append(
                f'<path d="M{x},124V376" stroke="{stroke}"/><text x="{x}" y="398" text-anchor="middle" font-size="14">{label}</text>'
            )
        for i, shots in enumerate(("1", "2", "4")):
            y = 162 + 85 * i
            if j == 0:
                svg.append(f'<text x="26" y="{y + 6}" font-size="16">{shots}-shot</text>')
            for pct, offset in (("50", -13), ("75", 13)):
                delta, low, high = data[category, shots, pct]
                a, b, c = [center + v * 182 / bound for v in (delta, low, high)]
                mid = y + offset
                svg.append(
                    f'<g stroke="{colors[pct]}" stroke-width="2"><title>{shots}-shot · {pct}% · {delta:+.2f} [{low:+.2f}, {high:+.2f}]</title>'
                    f'<path d="M{b},{mid}H{c} M{b},{mid - 5}v10 M{c},{mid - 5}v10"/>'
                    f'<circle cx="{a}" cy="{mid}" r="5" fill="{colors[pct]}"/></g>'
                )
    svg.append(
        '<text x="460" y="428" text-anchor="middle" font-size="15">負值偏向均勻分配　·　跨越 0 表示差異仍不確定　·　正值偏向自適應分配</text></svg>'
    )
    (root / "paired.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    render(p.parse_args().root)
