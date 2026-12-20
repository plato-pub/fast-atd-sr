"""Time window-attention kernels alone, on one real layer input: the qkv of block 1, layer 2 (shifted) of the O1-O10 model on
the benchmark tile, in fp16. Each variant: 5 warm-up calls, then 30 rounds in which every variant is timed once, in turn; the median is reported. Run from src/fast:
    ../../.venv/bin/python bench_kernel.py
Variants named 'no ...' switch part of a kernel off at compile time: their output is wrong; they show what that part costs."""
import statistics, time, torch
import atd_arch as fast, kernels
from common import TILE, build, image, parse_opt
torch.set_grad_enabled(False)

net = build(parse_opt('O1-O10'))
grab = {}
layer = net.layers[0].residual_group.layers[1]
layer.register_forward_hook(lambda m, a, o: grab.setdefault('a', a) and None)
net(image('knitter_input.png', TILE).to('mps').half())
xin, td, (h, w), params = grab['a']
a = layer.attn_win
qkv = layer.wqkv(layer.norm1(xin)).contiguous()
args = (h, w, a.num_heads, layer.shift_size, a.scale, a.relative_position_bias_table)


def o9_path():   # what O1-O10 runs for window attention, without the output projection
    b, n, c3 = qkv.shape
    q4 = torch.roll(qkv.reshape(b, h, w, c3), (-8, -8), (1, 2))
    win = fast.window_partition(q4, 16).view(-1, 256, c3)
    proj, a.proj = a.proj, torch.nn.Identity()
    y = a(win, rpi=params['rpi_sa'], mask=params['attn_mask'])
    a.proj = proj
    return torch.roll(fast.window_reverse(y.view(-1, 16, 16, c3 // 3), 16, h, w), (8, 8), (1, 2))


variants = {
    'O9 path (O1-O10)': o9_path,
    'K1': lambda: kernels.window_attention(qkv, *args),
    'K1.M1': lambda: kernels.window_attention_mma(qkv, *args),
    'K1.M1, no QK matmul': lambda: kernels.window_attention_mma(qkv, *args, defines=('NO_QK',)),
    'K1.M1, no PV matmul': lambda: kernels.window_attention_mma(qkv, *args, defines=('NO_PV',)),
    'K1.M1, no softmax': lambda: kernels.window_attention_mma(qkv, *args, defines=('NO_SOFTMAX',)),
    'K1.M1, no QK, PV or softmax': lambda: kernels.window_attention_mma(qkv, *args, defines=('NO_QK', 'NO_PV', 'NO_SOFTMAX')),
}
for extra in getattr(kernels, 'BENCH_VARIANTS', lambda q, a: {})(qkv, args).items():
    variants[extra[0]] = extra[1]
print(f'tile {h}x{w}, {h * w // 256} windows x {a.num_heads} heads, fp16; median of 30 rounds, variants alternating within each round')
for f in variants.values():
    for _ in range(5): f()
torch.mps.synchronize()
ts = {name: [] for name in variants}
for _ in range(30):          # round-robin, so drift in the machine's speed affects every variant alike
    for name, f in variants.items():
        t = time.perf_counter(); f(); torch.mps.synchronize(); ts[name].append(time.perf_counter() - t)
for name, v in ts.items():
    q = sorted(v)
    print(f'{name:32s} {statistics.median(v) * 1e3:7.2f} ms  (range of middle half {q[7] * 1e3:.2f}-{q[22] * 1e3:.2f})')
