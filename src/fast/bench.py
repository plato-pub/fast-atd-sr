"""Time the fast model (src/fast/atd_arch.py) with the given flags on the benchmark tile, then check its output.

The tile is 448 by 448 pixels of samples/knitter_input.png: rows 200-647, columns 150-597 (docs/performance/optimizations.md).
One warm-up run, then 5 timed runs; the fastest and slowest are dropped. After timing, the output is compared with the official code's fp32 output, with the
category sort order forced to the official run's. Run from the repository root:
    .venv/bin/python src/fast/bench.py --opt O1
The baseline (no flags) is timed with src/official/bench.py.
"""
import argparse, datetime, platform, subprocess, time
import numpy as np, torch
from common import DEVICE, TILE, SortOrders, build, dtype_of, image, parse_opt, psnr

def summary(times):
    """All times, then the min and max of the middle three after dropping the fastest and slowest of five, and a stability flag."""
    mid = sorted(times)[1:-1] if len(times) >= 5 else sorted(times)
    spread = (mid[-1] - mid[0]) / mid[0]
    return ('times: ' + ', '.join(f'{t:.3f}' for t in times) + f'; middle {len(mid)}: min {mid[0]:.3f}, max {mid[-1]:.3f}, '
            f'spread {spread:.1%}' + ('' if spread <= 0.01 else '  ** UNSTABLE: spread above 1%, rerun **'))


p = argparse.ArgumentParser()
p.add_argument('--opt', required=True, help="flags, e.g. 'O1' or 'O1,O3' or 'O1-O4' or 'all'")
p.add_argument('--runs', type=int, default=5)
a = p.parse_args()
opt = parse_opt(a.opt)
sync = {'mps': torch.mps.synchronize, 'cuda': torch.cuda.synchronize}.get(DEVICE, lambda: None)

net = build(opt)
x = image('knitter_input.png', TILE).to(DEVICE)
xin = x.to(dtype_of(net))

start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
t = time.perf_counter(); net(xin); sync(); warm = time.perf_counter() - t
times = []
for _ in range(a.runs):
    t = time.perf_counter(); net(xin); sync(); times.append(time.perf_counter() - t)
mem = torch.mps.driver_allocated_memory() / 2**30 if DEVICE == 'mps' else \
    torch.cuda.max_memory_reserved() / 2**30 if DEVICE == 'cuda' else float('nan')   # CUDA: peak held by PyTorch's allocator

# Correctness, after timing: the official code in fp32 records its sort orders; the fast model replays them.
orders = SortOrders()
ref_net = build(None)
ref = orders.run('rec', ref_net, x)[0].cpu()
del ref_net
out = orders.run('play', net, xin)[0].float().cpu()

power = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout.split('\n')[1].split('\t')[-1] \
    if platform.system() == 'Darwin' else ''
name = ','.join(sorted(opt, key=lambda f: ('OKB'.find(f[0]) % 9, int(f[1:]) if f[1:].isdigit() else 99, f)))
print(f'fast model, {name}, on {DEVICE} ({platform.node()}), torch {torch.__version__}: tile {tuple(x.shape[2:])}')
print(f'started {start}; power: {power.strip()}')
print(f'warm-up {warm:.3f} s')
print(summary(times))
print(f'GPU memory {"held by the driver" if DEVICE == "mps" else "peak reserved"} {mem:.1f} GiB; finite {torch.isfinite(out).all().item()}; '
      f'vs official fp32, forced sort order: {psnr(out, ref):.1f} dB')
