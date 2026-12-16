"""Draw the README chart from web/assets/results.json (no plotting library).

    python scripts/chart.py web/assets/results.json docs/preference-chart.svg

Grouped horizontal bars: share of choice trips where each system followed the
"quiet" and the "main" preference. Static image, light surface.
"""
import json
import sys
from html import escape

BLUE, ORANGE = "#257de0", "#f47230"  # validated categorical slots 1 and 2
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def main(src, dst):
    r = json.load(open(src))
    systems = r["systems"]
    W, left, right, top = 760, 300, 60, 78
    bar, gap, group_gap = 16, 2, 22
    plot_w = W - left - right
    H = top + len(systems) * (2 * bar + gap + group_gap) + 40
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>']
    nq = systems[0]["quiet"]["n_choice"]
    nm = systems[0]["main"]["n_choice"]
    s.append(f'<text x="20" y="28" font-size="16" font-weight="600" fill="{INK}">How often the route follows the request</text>')
    s.append(f'<text x="20" y="48" font-size="12" fill="{INK2}">Held-out trips where the preference changes the best route ({nq} quiet, {nm} main). Broken routes count as misses.</text>')
    # legend
    lx = left
    for col, name in ((BLUE, '"quiet streets"'), (ORANGE, '"main roads"')):
        s.append(f'<rect x="{lx}" y="58" width="10" height="10" rx="2" fill="{col}"/>')
        s.append(f'<text x="{lx + 15}" y="67" font-size="12" fill="{INK}">{name}</text>')
        lx += 130
    y0 = top
    plot_h = len(systems) * (2 * bar + gap + group_gap) - group_gap
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + t * plot_w
        s.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + plot_h}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{x:.1f}" y="{y0 + plot_h + 16}" font-size="11" fill="{INK2}" text-anchor="middle">{int(t * 100)}%</text>')
    y = y0
    for sy in systems:
        s.append(f'<text x="{left - 12}" y="{y + bar + 5}" font-size="13" fill="{INK}" text-anchor="end">{escape(sy["label"].replace(" (this page)", ""))}</text>')
        for i, (pref, col) in enumerate((("quiet", BLUE), ("main", ORANGE))):
            v = sy[pref]["followed"] or 0
            by = y + i * (bar + gap)
            w = max(v * plot_w, 1)
            # square at the baseline, 4px round at the data end
            s.append(f'<path d="M{left},{by} h{w - 4:.1f} q4,0 4,4 v{bar - 8} q0,4 -4,4 h-{w - 4:.1f} z" fill="{col}"/>')
            s.append(f'<text x="{left + w + 6:.1f}" y="{by + bar - 4}" font-size="12" fill="{INK}">{round(v * 100)}%</text>')
        y += 2 * bar + gap + group_gap
    s.append("</svg>")
    open(dst, "w").write("\n".join(s))


if __name__ == "__main__":
    main(*sys.argv[1:3])
