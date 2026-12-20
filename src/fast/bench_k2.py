"""Time category attention alone (K2 against what O1-O10 runs), on one real layer input: the attn_aca inputs of block 1, layer 1
of the O1-O10 model on the benchmark tile, in fp16. Both variants run the whole step: argmax, sort, attention and output
projection; they differ in the gather, padding copy, attention and scatter. 5 warm-up calls, then 30 rounds alternating; medians.
Run from src/fast:  ../../.venv/bin/python bench_k2.py"""
import statistics, time, torch
import atd_arch as fast
from common import TILE, build, image, parse_opt
torch.set_grad_enabled(False)

base = parse_opt('O1-O10')
net = build(base)
grab = {}
aca = net.layers[0].residual_group.layers[0].attn_aca
aca.register_forward_pre_hook(lambda m, a: grab.setdefault('a', a) and None)
net(image('knitter_input.png', TILE).to('mps').half())
args = grab['a']
print(f'qkv {tuple(args[0].shape)}, sim {tuple(args[1].shape)}, {args[0].dtype}')

variants = {'O path (O2, O3, O4, O10)': base, 'K2': base | {'K2'}}


def run(opt):
    fast.OPT.clear(); fast.OPT.update(opt)
    return aca(*args)


outs = {k: run(o).float() for k, o in variants.items()}
d = (outs['K2'] - outs['O path (O2, O3, O4, O10)']).abs().max().item()
print(f'largest difference K2 vs O path: {d:.2e} (output peak {outs["K2"].abs().max().item():.2f})')
times = {k: [] for k in variants}
for _ in range(5):
    for o in variants.values():
        run(o)
torch.mps.synchronize()
for _ in range(30):
    for k, o in variants.items():
        torch.mps.synchronize(); t = time.perf_counter()
        run(o); torch.mps.synchronize()
        times[k].append((time.perf_counter() - t) * 1000)
for k, ts in times.items():
    ts = sorted(ts)
    print(f'{k:28s} {statistics.median(ts):7.2f} ms  (range of middle half {ts[7]:.2f}-{ts[22]:.2f})')
