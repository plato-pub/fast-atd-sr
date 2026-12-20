"""Time each attention and FFN step alone on an NVIDIA GPU: what O1-O10 runs against its CUDA variants (O9-C, O10-C) and the
CUDA kernels (K1-C to K4-C), on one real layer's inputs: block 1 of the O1-O10 model on the benchmark tile, fp16 (layer 2,
which is shifted, for window attention; layer 1 for the rest). 5 warm-up calls, then 30 rounds alternating; medians.
Run from src/fast:  ../../.venv/bin/python bench_steps_cuda.py"""
import statistics, time, torch
import torch.nn.functional as F
import atd_arch as fast, kernels_cuda
from common import TILE, build, image, parse_opt
torch.set_grad_enabled(False)

base = parse_opt('O1-O10')
net = build(base)
grab = {}
L0, L1 = net.layers[0].residual_group.layers[0], net.layers[0].residual_group.layers[1]
L0.attn_aca.register_forward_pre_hook(lambda m, a: grab.setdefault('aca', a) and None)
L0.attn_atd.register_forward_pre_hook(lambda m, a: grab.setdefault('atd', a) and None)
L0.convffn.register_forward_pre_hook(lambda m, a: grab.setdefault('ffn', a) and None)
L1.register_forward_pre_hook(lambda m, a: grab.setdefault('win', a) and None)
net(image('knitter_input.png', TILE).to('cuda').half())
qkv_a, sim, xs = grab['aca']
x_d, td, _ = grab['atd']
x_f, _ = grab['ffn']
xin, td1, (h, w), params = grab['win']
qkv_w = L1.wqkv(L1.norm1(xin))
aca, atd, ffn, win = L0.attn_aca, L0.attn_atd, L0.convffn, L1.attn_win


def flags(f, *a):
    fast.OPT.clear(); fast.OPT.update(f)
    return a


def window_o(extra):   # what the layer runs for window attention under O9 / O9-C: roll, partition, attention, reverse, roll
    flags(base | extra)
    b, n, c3 = qkv_w.shape
    s = L1.shift_size
    q = torch.roll(qkv_w.reshape(b, h, w, c3), (-s, -s), (1, 2))
    y = win(fast.window_partition(q, 16).view(-1, 256, c3), rpi=params['rpi_sa'], mask=params['attn_mask'])
    y = fast.window_reverse(y.view(-1, 16, 16, c3 // 3), 16, h, w)
    return torch.roll(y, (s, s), (1, 2)).reshape(b, n, c3 // 3)


def window_k1c():
    return win.proj(kernels_cuda.window_attention(qkv_w, h, w, win.num_heads, L1.shift_size, win.scale, win.relative_position_bias_table))


conv = ffn.dwconv.depthwise_conv
h0 = torch.addmm(ffn.fc1.bias[:, None], ffn.fc1.weight, x_f[0].t())
variants = {
    'window: O9 (heads padded to 64)': lambda: window_o(set()),
    'window: O9-C (heads padded to 40)': lambda: window_o({'O9-C'}),
    'window: K1-C': window_k1c,
    'category: O10 (64)': lambda: (flags(base), aca(qkv_a, sim, xs))[1],
    'category: O10-C (40)': lambda: (flags(base | {'O10-C'}), aca(qkv_a, sim, xs))[1],
    'category: K2-C': lambda: (flags(base | {'K2-C'}), aca(qkv_a, sim, xs))[1],
    'dictionary: O path + argmax': lambda: (flags(base), (lambda r: (r, torch.argmax(r[1], -1)))(atd(x_d, td, xs)))[1],
    'dictionary: K3-C': lambda: (flags(base | {'K3-C'}), atd(x_d, td, xs))[1],
    'FFN: O7 (whole)': lambda: (flags(base), ffn(x_f, xs))[1],
    'FFN: K4-C (whole)': lambda: (flags(base | {'K4-C'}), ffn(x_f, xs))[1],
    'FFN middle: O7': lambda: (lambda a: a + conv(a.view(1, -1, *xs)).view(a.shape[0], -1))(ffn.act(h0)),
    'FFN middle: K4-C kernel': lambda: kernels_cuda.ffn_mid(h0, xs[0], xs[1], conv[0].weight, conv[0].bias),
}
print(f'tile {h}x{w}, {torch.cuda.get_device_name(0)}, torch {torch.__version__}')
ref = window_o(set())     # attn_win includes its output projection, so window_k1c applies it too
d = (ref - window_o({'O9-C'})).abs().max().item(), (ref - window_k1c()).abs().max().item()
print(f'window differences against O9: O9-C {d[0]:.2e}; K1-C {d[1]:.2e} (output peak {ref.abs().max().item():.2f})')
times = {k: [] for k in variants}
for _ in range(5):
    for f in variants.values():
        f()
for _ in range(30):
    for k, f in variants.items():
        torch.cuda.synchronize(); t = time.perf_counter()
        f(); torch.cuda.synchronize()
        times[k].append((time.perf_counter() - t) * 1000)
fast.OPT.clear()
for k, ts in times.items():
    ts = sorted(ts)
    print(f'{k:36s} {statistics.median(ts):7.2f} ms  (range of middle half {ts[7]:.2f}-{ts[22]:.2f})')
