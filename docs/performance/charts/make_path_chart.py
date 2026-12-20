"""Draw the optimizations as a path to the best time: docs/performance/charts/optimization-path.svg.

Reads the rows of one machine in the tables of docs/performance/optimizations.md: the M4 Pro (optimization-path.svg) and the
RTX 2080 Ti (optimization-path-cuda.svg). The vertical axis is the time of the whole stack
(cumulative min). The horizontal axis advances only at a milestone: a step whose paired before/after cumulative ratio shows it at
least 1.5% faster. A step that is not (no gain, or slower) is a detour: a dashed branch from the current milestone into the next
column, where all attempts from that point line up. The 1.5% bar is above the noise of a paired measurement (spreads up to 1%).
Run:  python3 docs/performance/charts/make_path_chart.py
"""
import html, pathlib, re

HERE = pathlib.Path(__file__).parent
DOC = HERE.parent / 'optimizations.md'
OUT = HERE / 'optimization-path.svg'
GAIN = 0.985
HARDWARE = {   # key: (first cell of its table rows, name in the title, output file, lowest top of the time axis in s)
    'm4': ('M4 Pro MacBook Pro', 'the M4 Pro', OUT, 16.0, HERE / 'stack-time.svg', 'Metal'),
    'rtx': ('RTX 2080 Ti', 'the RTX 2080 Ti', HERE / 'optimization-path-cuda.svg', 7.0, HERE / 'stack-time-cuda.svg', 'CUDA'),
}

# One sentence per step for the legend below the chart (the section titles in optimizations.md are the long form).
DESCRIPTIONS = {   # name: (what it does, why)
    'Baseline': ('The official ATD v1 code, in fp32', 'the reference every step is timed and checked against'),
    'O1': ('Run in fp16, keeping one overflowing convolution and the final LayerNorm in fp32', 'halves the memory every step moves'),
    'O2': ('Gather pixels into category order with index_select', 'the official expanded torch.gather is slow on the GPU'),
    'O3': ('Put results back in place with index_copy_', 'avoids building the inverse order and a second gather'),
    'O4': ('Skip the padding copy when there is nothing to pad', 'the copy is wasted work at these sizes'),
    'O5': ('Make the tokens contiguous once after each block', 'later layers then read memory in order'),
    'O6': ('Build the shift mask once, on the GPU', 'the official code rebuilds it on the CPU every call'),
    'O7': ('Have fc1 write channels-first so the FFN needs no transposes', 'each transpose copied a tensor twice the model width'),
    'O8': ('Add the position bias and mask to the scores in place', 'saves allocating a new score tensor'),
    'O9': ("Window attention through PyTorch's fused attention, heads padded to 64", 'one kernel instead of separate matmuls and softmax'),
    'O10': ("Category attention through PyTorch's fused attention, heads padded to 64", 'the same fusion for the other attention'),
    'K1': ('Our Metal kernel for all of window attention, shift and mask done by addressing', 'no padding, no rolled copies, one pass'),
    'K1.M1': ("K1's matrix multiplies on 8 x 8 SIMD-group matrix instructions", 'fewer threadgroup-memory reads per multiply-add'),
    'K1.M5': ('K1.M with fewer queries per SIMD group and the softmax in registers', 'M1 ran out of registers'),
    'K1.M7': ('K1.M5 with its matrix inputs in fp16', 'halves the data staged and moved'),
    'K2': ('Our Metal kernel for category attention, reading and writing pixels through the sort order', 'no gather, padding copy, padded heads or scatter'),
    'K3': ('Our Metal kernel for the dictionary-attention scores: normalise, score, scale, softmax and argmax in one pass', 'one pass over the weights instead of five'),
    'K4': ('Our Metal kernel for the FFN middle: GELU, 5 × 5 depthwise convolution, bias, GELU and residual add in one pass', 'one pass over the 420-channel hidden image instead of four'),
    'K1.R5': ('K1 told its threadgroup size, with the query held in fp16', 'frees registers for the compiler'),
    'O9-C': ('O9 with heads padded to 40 instead of 64', "CUDA's memory-efficient attention needs only a multiple of 8"),
    'O10-C': ('O10 with heads padded to 40 instead of 64', 'the same, for category attention'),
    'K1-C': ('K1 as a CUDA kernel: all of window attention in one pass', 'no padding, no rolled copies, no bias-and-mask tensor'),
    'K2-C': ('K2 as a CUDA kernel: category attention through the sort order', 'no gather, padding copy, padded heads or scatter'),
    'K3-C': ('K3 as a CUDA kernel: dictionary-attention scores, softmax and argmax', 'one pass over the weights instead of five'),
    'K4-C': ('K4 as a CUDA kernel: the FFN middle in one pass', 'one pass over the hidden image instead of four'),
}


def steps(row='M4 Pro MacBook Pro'):
    """[(name, title, before, after)] in document order; before/after are the cumulative mins on the machine whose table rows
    start with row."""
    out, flag, title, variant, before = [], None, '', None, None
    for line in DOC.read_text().splitlines():
        m = re.match(r'## (Baseline|[OK]\d+(?:\.[A-Z])?(?:-C)?)\.?\s*(.*)', line)
        if m:
            flag, title, variant, before = m.group(1), m.group(2), None, None
            continue
        if line.startswith('## '):
            flag = None
        if not flag or not line.startswith('|'):
            continue
        cells = [c.strip().strip('*') for c in line.strip('|').split('|')]
        secs = lambda c: float(c.split()[0])
        try:                    # a row whose time is not a number: a machine not measured, or a step that does not run on it
            secs(cells[1] if flag == 'Baseline' else cells[4])
        except (ValueError, IndexError):
            continue
        if flag == 'Baseline' and cells[0] == row:
            out.append(('Baseline', 'Official code, fp32', None, secs(cells[1])))
        elif cells[0].startswith(row):
            variant = cells[0].split(',')[1].strip() if ',' in cells[0] else None
            if cells[1].startswith('before'):
                before = secs(cells[4])
        elif cells[0] == '' and cells[1].startswith('after') and before is not None:
            name = f'{flag[:-1]}{variant}' if variant else flag      # K1.M + M5 -> K1.M5
            out.append((name, title, before, secs(cells[4])))
            before = None
    return out


def layout(data):
    """Nodes: (name, title, x, time, kind, parent index); kind is 'milestone' or 'detour'."""
    nodes, x, cur = [], 0, None
    for name, title, before, after in data:
        if before is None:
            nodes.append((name, title, 0, after, 'milestone', None)); cur = 0
            continue
        if after / before <= GAIN:
            x += 1
            nodes.append((name, title, x, after, 'milestone', cur)); cur = len(nodes) - 1
        else:
            nodes.append((name, title, x + 1, after, 'detour', cur))
    return nodes


# Where a reason holds on one machine only: the RTX 2080 Ti's own lines.
CUDA_DESCRIPTIONS = {
    'O2': ('Gather pixels into category order with index_select', "on CUDA the official torch.gather is already as fast"),
    'O3': ('Put results back in place with index_copy_', 'on CUDA the official inverse gather is not slow either'),
}
# Detours that stay in the stack and the default flags although they gain under 1.5% (the owner's decision): drawn in red.
CUDA_KEPT = {'K2-C', 'K3-C'}


def svg(nodes, who='the M4 Pro', floor=16.0, notes=None, kept=()):
    notes = {**DESCRIPTIONS, **(notes or {})}
    red = '#cf222e'
    W, PH, L, R, T, B = 1000, 820, 64, 120, 70, 70        # PH: height of the plot part; the legend goes below it
    rows = len(nodes)
    H = PH + 20 + rows * 20 + 16
    xmax = max(n[2] for n in nodes)
    ymax = max(floor, max(n[3] for n in nodes) * 1.08)
    px = lambda x: L + (W - L - R) * x / xmax
    has_ms = {n[2] for n in nodes if n[4] == 'milestone'}
    pd = lambda x: px(x) + (22 if x in has_ms else 0)     # detours sit a little right of a milestone in the same column
    py = lambda v: T + (PH - T - B) * (1 - v / ymax)
    blue, grey, ink, ink2, grid = '#257de0', '#8a8a8a', '#191919', '#666666', '#e6e6e6'
    e = []
    e.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    e.append(f'<text x="{L}" y="30" font-size="20" font-weight="700" fill="{ink}">ATD on {who}: the path to the best time</text>')
    e.append(f'<text x="{L}" y="52" font-size="13" fill="{ink2}">Whole-model time of the stack; a step moves right only if it makes the stack at least 1.5% faster. Dashed: detours that did not. Green: helped; red: did not.</text>')
    for v in range(0, int(ymax) + 1, 1):
        e.append(f'<line x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="{grid}"/>')
        e.append(f'<text x="{L - 8}" y="{py(v) + 4:.1f}" font-size="12" fill="{ink2}" text-anchor="end">{v} s</text>')
    # column labels: the milestone in each column, or "attempts" if none
    for x in range(xmax + 1):
        ms = [n for n in nodes if n[2] == x and n[4] == 'milestone']
        lab = ms[0][0] if ms else 'tried'
        e.append(f'<text x="{px(x):.1f}" y="{PH - B + 22}" font-size="12" fill="{ink2}" text-anchor="middle">{html.escape(lab)}</text>')
    e.append(f'<text x="{(L + W - R) / 2}" y="{PH - 18}" font-size="12" fill="{ink2}" text-anchor="middle">milestones, left to right</text>')
    # edges
    for name, title, x, v, kind, par in nodes:
        if par is None:
            continue
        p = nodes[par]
        if kind == 'milestone':
            e.append(f'<line x1="{px(p[2]):.1f}" y1="{py(p[3]):.1f}" x2="{px(x):.1f}" y2="{py(v):.1f}" stroke="{blue}" stroke-width="2.5"/>')
        else:
            e.append(f'<line x1="{px(p[2]):.1f}" y1="{py(p[3]):.1f}" x2="{pd(x):.1f}" y2="{py(v):.1f}" stroke="{red if name in kept else grey}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    # nodes; then labels: milestones below-left of their point, detours to the right, spread apart within a column
    for i, (name, title, x, v, kind, par) in enumerate(nodes):
        speed = nodes[0][3] / v
        tip = f'{name}: {title}\n{v:.3f} s, {speed:.2f}x the baseline' + ('' if par is None else f'\n{"milestone" if kind == "milestone" else "detour: not 1.5% faster than " + nodes[par][0]}')
        if name in kept:
            tip += '; kept in the stack'
        colour = blue if kind == 'milestone' else red if name in kept else grey
        r = 5 if kind == 'milestone' else 4
        cx = px(x) if kind == 'milestone' else pd(x)
        e.append(f'<g><title>{html.escape(tip)}</title><circle cx="{cx:.1f}" cy="{py(v):.1f}" r="{r}" '
                 f'fill="{colour if kind == "milestone" else "#ffffff"}" stroke="{colour}" stroke-width="2"/></g>')
    for x in range(xmax + 1):
        # bottom first, each label just above its point and at least 15 px above the one below: clear of the path, which runs lower
        ds = sorted((n for n in nodes if n[2] == x and n[4] == 'detour'), key=lambda n: -py(n[3]))
        last = 1e9
        for name, title, _, v, kind, par in ds:
            y = min(py(v) - 5, last - 15); last = y
            e.append(f'<text x="{pd(x) + 9:.1f}" y="{y:.1f}" font-size="12" fill="{red if name in kept else ink2}">{html.escape(name)} {v + 1e-9:.2f} s</text>')
    for name, title, x, v, kind, par in nodes:
        if kind != 'milestone':
            continue
        if x == 0:
            e.append(f'<text x="{px(x) + 9:.1f}" y="{py(v) - 8:.1f}" font-size="12" font-weight="600" fill="{ink}">{html.escape(name)} {v + 1e-9:.2f} s</text>')
        else:
            e.append(f'<text x="{px(x) - 7:.1f}" y="{py(v) + 18:.1f}" font-size="12" font-weight="600" fill="{ink}" text-anchor="end">{html.escape(name)} {v + 1e-9:.2f} s</text>')
    # legend below the chart: one line per step, green with a check if it helped the cumulative time, red with a cross if not
    green = '#1a7f37'
    e.append(f'<line x1="{L}" x2="{W - 24}" y1="{PH + 4}" y2="{PH + 4}" stroke="{grid}"/>')
    colw = 0
    for k, (name, title, x, v, kind, par) in enumerate(nodes):
        col, row = divmod(k, rows)
        tx, ty = L + col * colw, PH + 24 + row * 20
        if par is None:
            colour, mark = ink2, '\u2022'
        elif kind == 'milestone':
            colour, mark = green, '\u2713'
        else:
            colour, mark = red, '\u2717'
        what, why = notes.get(name, (title, ''))
        text = f'{mark} {name}: {what}' + (f' - {why}.' if why else '.')
        e.append(f'<text x="{tx:.1f}" y="{ty}" font-size="12" fill="{colour}"><title>{html.escape(title)}</title>{html.escape(text)}</text>')
    # key for the lines
    lx, ly = W - R - (430 if kept else 270), T - 8
    e.append(f'<line x1="{lx}" x2="{lx + 24}" y1="{ly}" y2="{ly}" stroke="{blue}" stroke-width="2.5"/><text x="{lx + 30}" y="{ly + 4}" font-size="12" fill="{ink}">path (milestone)</text>')
    e.append(f'<line x1="{lx + 150}" x2="{lx + 174}" y1="{ly}" y2="{ly}" stroke="{grey}" stroke-width="1.5" stroke-dasharray="5 4"/><text x="{lx + 180}" y="{ly + 4}" font-size="12" fill="{ink}">detour</text>')
    if kept:
        e.append(f'<line x1="{lx + 250}" x2="{lx + 274}" y1="{ly}" y2="{ly}" stroke="{red}" stroke-width="1.5" stroke-dasharray="5 4"/><text x="{lx + 280}" y="{ly + 4}" font-size="12" fill="{ink}">kept, does not help</text>')
    body = '\n'.join(e)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'font-family="-apple-system, Helvetica, Arial, sans-serif" role="img" '
            f'aria-label="Path of whole-model time through the optimizations, from {nodes[0][3]:.2f} s to '
            f'{min(n[3] for n in nodes):.2f} s">\n{body}\n</svg>\n')


if __name__ == '__main__':
    for row, who, out, floor, _, _ in HARDWARE.values():
        data = steps(row)
        if len(data) < 2:
            continue
        nodes = layout(data)
        cuda = 'RTX' in row
        out.write_text(svg(nodes, who, floor, CUDA_DESCRIPTIONS if cuda else None, CUDA_KEPT if cuda else ()))
        for name, title, x, v, kind, par in nodes:
            print(f'{x:2d} {kind:9s} {name:8s} {v:6.3f} s')
        print(f'wrote {out}')
