"""Time two configurations against each other on the benchmark tile, alternating their passes, so that a machine that speeds up or
slows down during the measurement affects both equally.

Each side gets one warm-up run, then 5 timed runs, interleaved (before, after, before, after, ...). For each side the fastest and
slowest runs are dropped and the min and max of the middle 3 are reported; a spread above 1% is flagged. Run from the repository root:
    .venv/bin/python src/fast/bench_pair.py --before base --after O3
    .venv/bin/python src/fast/bench_pair.py --before O1-O2 --after O1-O3
'base' is the official code. Both models are built in one process; the flags (a module-level set) are switched before every pass.
"""
import argparse, datetime, platform, subprocess, time
import torch
import atd_arch as fast
from common import DEVICE, TILE, build, dtype_of, image, parse_opt

p = argparse.ArgumentParser()
p.add_argument('--before', required=True, help="'base' for the official code, or flags such as 'O1-O2'")
p.add_argument('--after', required=True)
p.add_argument('--runs', type=int, default=5)
a = p.parse_args()
sync = {'mps': torch.mps.synchronize, 'cuda': torch.cuda.synchronize}.get(DEVICE, lambda: None)
torch.set_grad_enabled(False)


def summary(times):
    mid = sorted(times)[1:-1] if len(times) >= 5 else sorted(times)
    spread = (mid[-1] - mid[0]) / mid[0]
    return ('times: ' + ', '.join(f'{t:.3f}' for t in times) + f'; middle {len(mid)}: min {mid[0]:.3f}, max {mid[-1]:.3f}, '
            f'spread {spread:.1%}' + ('' if spread <= 0.01 else '  ** UNSTABLE: spread above 1%, rerun **'))


x = image('knitter_input.png', TILE).to(DEVICE)
sides = []
for label in (a.before, a.after):
    opt = None if label == 'base' else parse_opt(label)
    net = build(opt)
    sides.append({'label': label, 'opt': opt, 'net': net, 'x': x.to(dtype_of(net)), 'times': []})


def run(s):
    if s['opt'] is not None:
        fast.OPT.clear(); fast.OPT.update(s['opt'])
    t = time.perf_counter(); s['net'](s['x']); sync()
    return time.perf_counter() - t


power = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout.split('\n')[1].split('\t')[-1].strip() \
    if platform.system() == 'Darwin' else ''
print(f'pair on {DEVICE} ({platform.node()}), torch {torch.__version__}: tile {tuple(x.shape[2:])}')
print(f'started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}; power: {power}')
for s in sides:
    s['warm'] = run(s)
for _ in range(a.runs):
    for s in sides:
        s['times'].append(run(s))
for s in sides:
    print(f"{'before' if s is sides[0] else 'after '} {s['label']}: warm-up {s['warm']:.3f} s; {summary(s['times'])}")
b, f = (sorted(s['times'])[len(s['times']) // 2] for s in sides)
print(f'after / before, medians: {f / b:.3f}  ({b / f:.2f}x faster)')
