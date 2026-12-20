"""Time the FFN alone (K4 against what O1-O10 runs, O7's FFN), on one real layer input: the FFN input of block 1, layer 1
of the O1-O10 model on the benchmark tile, in fp16. Also times the pieces of O7's FFN separately.
5 warm-up calls, then 30 rounds alternating; medians. Run from src/fast:  ../../.venv/bin/python bench_k4.py"""
import statistics, time, torch
import atd_arch as fast, kernels
from common import TILE, build, image, parse_opt
torch.set_grad_enabled(False)

base = parse_opt('O1-O10')
net = build(base)
grab = {}
ffn = net.layers[0].residual_group.layers[0].convffn
ffn.register_forward_pre_hook(lambda m, a: grab.setdefault('a', a) and None)
net(image('knitter_input.png', TILE).to('mps').half())
x, xs = grab['a']
print(f'x {tuple(x.shape)}, image {xs}, {x.dtype}')
conv = ffn.dwconv.depthwise_conv
h0 = torch.addmm(ffn.fc1.bias[:, None], ffn.fc1.weight, x[0].t())
g1 = ffn.act(h0)


def run(flags):
    fast.OPT.clear(); fast.OPT.update(flags)
    return ffn(x, xs)


variants = {
    'O7 FFN (whole)': lambda: run(base),
    'K4 FFN (whole)': lambda: run(base | {'K4'}),
    'fc1 (addmm)': lambda: torch.addmm(ffn.fc1.bias[:, None], ffn.fc1.weight, x[0].t()),
    'GELU 1': lambda: ffn.act(h0),
    'conv + GELU 2': lambda: conv(g1.view(1, -1, *xs)),
    'O7 middle (GELU, conv, GELU, add)': lambda: (lambda a: a + conv(a.view(1, -1, *xs)).view(a.shape[0], -1))(ffn.act(h0)),
    'K4 kernel (same middle)': lambda: kernels.ffn_mid(h0, xs[0], xs[1], conv[0].weight, conv[0].bias),
    **{f'{n} kernel ({" ".join(d)})': (lambda d=d: kernels.ffn_mid(h0, xs[0], xs[1], conv[0].weight, conv[0].bias, d))
       for n, d in kernels.K4_VERSIONS.items()},
    'fc2 (addmm)': lambda: torch.addmm(ffn.fc2.bias[:, None], ffn.fc2.weight, g1),
}
o, k = run(base), run(base | {'K4'})
print(f'difference K4 vs O7: {(o - k).abs().max().item():.2e} (peak {o.abs().max().item():.2f})')
times = {n: [] for n in variants}
for _ in range(5):
    for f in variants.values():
        f()
for _ in range(30):
    for n, f in variants.items():
        torch.mps.synchronize(); t = time.perf_counter()
        f(); torch.mps.synchronize()
        times[n].append((time.perf_counter() - t) * 1000)
fast.OPT.clear()
for n, ts in times.items():
    ts = sorted(ts)
    print(f'{n:36s} {statistics.median(ts):7.2f} ms  (range of middle half {ts[7]:.2f}-{ts[22]:.2f})')
