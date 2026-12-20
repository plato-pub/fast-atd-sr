"""Time the official ATD v1 code (atd_arch.py, unchanged except its imports) on the project's benchmark tile.

The tile is 448 by 448 pixels of samples/knitter_input.png: rows 200-647, columns 150-597 (docs/performance/optimizations.md).
Run from the repository root, with the PyTorch venv:
    .venv/bin/python src/official/bench.py              # fp32 on the GPU
    .venv/bin/python src/official/bench.py --fp16       # plain fp16 (fails: the fp32 shift mask mixes types)
It prints all timed runs, the min and max of the middle three, and saves the output as out/official-<precision>.npy and .png.
"""
import argparse, datetime, pathlib, platform, subprocess, sys, time
import numpy as np, torch
from PIL import Image
from safetensors.torch import load_file

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from atd_arch import ATD

def summary(times):
    """All times, then the min and max of the middle three after dropping the fastest and slowest of five, and a stability flag."""
    mid = sorted(times)[1:-1] if len(times) >= 5 else sorted(times)
    spread = (mid[-1] - mid[0]) / mid[0]
    return ('times: ' + ', '.join(f'{t:.3f}' for t in times) + f'; middle {len(mid)}: min {mid[0]:.3f}, max {mid[-1]:.3f}, '
            f'spread {spread:.1%}' + ('' if spread <= 0.01 else '  ** UNSTABLE: spread above 1%, rerun **'))


p = argparse.ArgumentParser()
p.add_argument('--fp16', action='store_true', help='convert the whole model to fp16, as the official code would')
p.add_argument('--runs', type=int, default=5, help='timed runs after one warm-up run')
p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
a = p.parse_args()
sync = {'mps': torch.mps.synchronize, 'cuda': torch.cuda.synchronize}.get(a.device, lambda: None)
torch.set_grad_enabled(False)

# The official x4 configuration (options/test/003_ATD_SRx4_finetune.yml at d25fd84). category_size is not stored in the
# checkpoint; 256 is the official x4 value (docs/learning/atd-reading-notes.md, section 4).
net = ATD(upscale=4, img_size=64, embed_dim=210, depths=[6] * 6, num_heads=[6] * 6, window_size=16, category_size=256,
          num_tokens=128, reducted_dim=20, convffn_kernel_size=5, img_range=1., mlp_ratio=2, upsampler='pixelshuffle')
net.load_state_dict(load_file('weights/4xNomosWebPhoto_atd.safetensors'), strict=True)
net = net.to(a.device).eval()
dt = torch.float16 if a.fp16 else torch.float32
net = net.to(dt)

tile = np.asarray(Image.open('samples/knitter_input.png').convert('RGB'))[200:648, 150:598]
x = torch.from_numpy(tile.copy()).permute(2, 0, 1)[None].to(a.device, dt).div(255)

start = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
t = time.perf_counter(); out = net(x); sync(); warm = time.perf_counter() - t   # warm-up run, also the saved output
times = []
for _ in range(a.runs):
    t = time.perf_counter(); net(x); sync(); times.append(time.perf_counter() - t)

o = out[0].float().permute(1, 2, 0).cpu().numpy()
finite = np.isfinite(o).mean()
name = f'official-{"fp16" if a.fp16 else "fp32"}'
pathlib.Path('out').mkdir(exist_ok=True)
np.save(f'out/{name}.npy', o)
Image.fromarray((np.nan_to_num(o).clip(0, 1) * 255).round().astype(np.uint8)).save(f'out/{name}.png')
mem = torch.mps.driver_allocated_memory() / 2**30 if a.device == 'mps' else \
    torch.cuda.max_memory_reserved() / 2**30 if a.device == 'cuda' else float('nan')   # CUDA: peak held by PyTorch's allocator
print(f'{name} on {a.device} ({platform.node()}), torch {torch.__version__}: tile {tuple(x.shape[2:])} -> {o.shape[:2]}')
power = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout.split('\n')[1].split('\t')[-1] \
    if platform.system() == 'Darwin' else ''
print(f'started {start}; power: {power.strip()}')
print(f'warm-up {warm:.3f} s')
print(summary(times))
print(f'finite outputs {finite:.1%}; GPU memory {"held by the driver" if a.device == "mps" else "peak reserved"} {mem:.1f} GiB')
