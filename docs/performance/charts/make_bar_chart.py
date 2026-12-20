"""Draw the stack's time after each milestone as a static bar chart: docs/performance/charts/stack-time.svg for the M4 Pro and
stack-time-cuda.svg for the RTX 2080 Ti.

The same numbers as the path chart (make_path_chart.py reads them from optimizations.md), as a picture that needs no
JavaScript, for the README. Run:  python3 docs/performance/charts/make_bar_chart.py
"""
import html, pathlib
from make_path_chart import DESCRIPTIONS, HARDWARE, layout, steps


def svg(ms, who='the M4 Pro', tmax=16.0, lang='Metal'):
    W, L, R, T, row, bh = 900, 70, 110, 78, 34, 20
    H = T + row * len(ms) + 40
    base = ms[0][3]
    px = lambda v: L + (W - L - R) * v / tmax
    ink, ink2, grid, blue, teal = '#191919', '#666666', '#e6e6e6', '#257de0', '#1a9e77'
    e = [f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="30" font-size="20" font-weight="700" fill="{ink}">ATD on {who}: {base:.2f} s to {ms[-1][3] + 1e-9:.2f} s, {base / ms[-1][3]:.2f}× faster</text>',
         f'<text x="{L}" y="52" font-size="13" fill="{ink2}">Whole-model time for one 448 × 448 tile enlarged ×4, after each step that made the stack at least 1.5% faster.</text>']
    for v in range(0, int(tmax) + 1, 2 if tmax > 8 else 1):
        e.append(f'<line x1="{px(v):.1f}" x2="{px(v):.1f}" y1="{T - 6}" y2="{H - 34}" stroke="{grid}"/>')
        e.append(f'<text x="{px(v):.1f}" y="{H - 16}" font-size="12" fill="{ink2}" text-anchor="middle">{v} s</text>')
    for i, (name, title, x, v, kind, par) in enumerate(ms):
        y = T + i * row
        colour = ink2 if name == 'Baseline' else (blue if name.startswith('O') else teal)
        what = DESCRIPTIONS.get(name, (title, ''))[0]
        e.append(f'<text x="{L - 8}" y="{y + bh / 2 + 4:.1f}" font-size="12" font-weight="600" fill="{ink}" text-anchor="end">{html.escape(name)}</text>')
        e.append(f'<rect x="{L}" y="{y}" width="{px(v) - L:.1f}" height="{bh}" rx="3" fill="{colour}"><title>{html.escape(name)}: {html.escape(what)}; {v:.3f} s</title></rect>')
        e.append(f'<text x="{px(v) + 6:.1f}" y="{y + bh / 2 + 4:.1f}" font-size="12" fill="{ink}">{v + 1e-9:.2f} s'
                 + ('' if name == 'Baseline' else f'  ·  {base / v:.2f}×') + '</text>')
    # key
    kx, ky = px(tmax * 9.5 / 16), T + row * (len(ms) - 3)              # beside the short bars at the bottom
    for j, (c, lab) in enumerate(((blue, 'standard PyTorch (O)'), (teal, f'new {lang} kernel (K)'))):
        e.append(f'<rect x="{kx:.1f}" y="{ky + j * 20}" width="12" height="12" rx="2" fill="{c}"/><text x="{kx + 18:.1f}" y="{ky + j * 20 + 10}" font-size="12" fill="{ink}">{lab}</text>')
    body = '\n'.join(e)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, Helvetica, Arial, sans-serif" '
            f'role="img" aria-label="Bar chart of whole-model time after each milestone, from {base:.2f} s to {ms[-1][3]:.2f} s">\n{body}\n</svg>\n')


if __name__ == '__main__':
    for row, who, _, floor, out, lang in HARDWARE.values():
        data = steps(row)
        if len(data) < 2:
            continue
        ms = [n for n in layout(data) if n[4] == 'milestone']
        out.write_text(svg(ms, who, floor, lang))
        for n in ms:
            print(f'{n[0]:8s} {n[3]:.3f} s')
        print('wrote', out)
