"""Time dictionary attention alone (K3 against what O1-O10 runs), on one real layer input: the attn_atd inputs of block 1,
layer 1 of the O1-O10 model on the benchmark tile, in fp16. Both variants include what K3 replaces in AC_MSA (the argmax).
5 warm-up calls, then 30 rounds alternating; medians. Run from src/fast:  ../../.venv/bin/python bench_k3.py"""
import statistics, time, torch
import atd_arch as fast, kernels
import torch.nn.functional as F
from common import TILE, build, image, parse_opt
torch.set_grad_enabled(False)

base = parse_opt('O1-O10')
net = build(base)
grab = {}
atd = net.layers[0].residual_group.layers[0].attn_atd
atd.register_forward_pre_hook(lambda m, a: grab.setdefault('a', a) and None)
net(image('knitter_input.png', TILE).to('mps').half())
x, td, xs = grab['a']
print(f'x {tuple(x.shape)}, td {tuple(td.shape)}, {x.dtype}')


def o_path():
    fast.OPT.clear(); fast.OPT.update(base)
    y, sim = atd(x, td, xs)
    return y, sim, torch.argmax(sim, -1)


def k3():
    fast.OPT.clear(); fast.OPT.update(base | {'K3'})
    y, sim = atd(x, td, xs)
    return y, sim, atd.k3_ids


def k3_scores_only():   # the kernel alone, without the weighted sum
    q = atd.wq(x); k = atd.wk(td)
    kf = F.normalize(k.float(), dim=-1) * (1 + torch.clamp(atd.scale.float(), 0, 1) * 4.852)[:, None]
    return kernels.dictionary_scores(q, kf)


def o_scores_only():    # what K3's kernel replaces: normalise, score, scale, softmax, argmax
    q = atd.wq(x); k = atd.wk(td)
    a = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
    a = (a * (1 + torch.clamp(atd.scale, 0, 1) * 4.852)).softmax(-1)
    return a, a.argmax(-1)


def weighted_sum_only():
    return torch.bmm(o_path()[1], atd.wv(td))


variants = {'O path (whole step)': o_path, 'K3 (whole step)': k3, 'O path, scores only': o_scores_only,
            'K3 kernel, scores only': k3_scores_only}
(oy, os_, oi), (ky, ks, ki) = o_path(), k3()
print(f'differences: output {(oy - ky).abs().max().item():.2e} (peak {oy.abs().max().item():.2f}), weights '
      f'{(os_ - ks).abs().max().item():.2e}, category ids differ at {(oi != ki).float().mean().item() * 100:.3f}% of pixels')
times = {k: [] for k in variants}
for _ in range(5):
    for f in variants.values():
        f()
for _ in range(30):
    for k, f in variants.items():
        torch.mps.synchronize(); t = time.perf_counter()
        f(); torch.mps.synchronize()
        times[k].append((time.perf_counter() - t) * 1000)
fast.OPT.clear()
for k, ts in times.items():
    ts = sorted(ts)
    print(f'{k:28s} {statistics.median(ts):7.2f} ms  (range of middle half {ts[7]:.2f}-{ts[22]:.2f})')
