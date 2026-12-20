"""Check that the official ATD v1 code (atd_arch.py) works: run it on the parrot and compare with the original photo.
Correctness only; time it with bench.py on the benchmark machine. The fast model is compared with this code by
src/fast/check.py.

Run from the repository root:
    .venv/bin/python src/official/check.py
Saves out/official-k23.png.
"""
import pathlib, sys
import numpy as np, torch
from PIL import Image
from safetensors.torch import load_file

root = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / 'src/official')]
from atd_arch import ATD

torch.set_grad_enabled(False)
dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
official = ATD(upscale=4, img_size=64, embed_dim=210, depths=[6] * 6, num_heads=[6] * 6, window_size=16, category_size=256,
               num_tokens=128, reducted_dim=20, convffn_kernel_size=5, img_range=1., mlp_ratio=2, upsampler='pixelshuffle')
official.load_state_dict(load_file(root / 'weights/4xNomosWebPhoto_atd.safetensors'), strict=True)
official = official.to(dev).eval()

load = lambda f: torch.from_numpy(np.asarray(Image.open(root / 'samples' / f).convert('RGB'), dtype=np.float32) / 255)
x = load('k23_clean_input.png').permute(2, 0, 1)[None].to(dev)                  # 1 by 3 by 128 by 192
truth = load('k23_original.png')                                                 # 512 by 768 by 3


def psnr(a, b):
    """PSNR of two images with values from 0 to 1, after clipping, as the saved PNGs would be."""
    mse = ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean().item()
    return float('inf') if mse == 0 else 10 * np.log10(1 / mse)


a = official(x)[0].permute(1, 2, 0).cpu()
pathlib.Path(root / 'out').mkdir(exist_ok=True)
Image.fromarray((a.clamp(0, 1).numpy() * 255).round().astype(np.uint8)).save(root / 'out/official-k23.png')
print(f'device {dev}; input {tuple(x.shape[2:])} -> output {tuple(a.shape[:2])}; finite {torch.isfinite(a).all().item()}')
print(f'official vs original photo: {psnr(a, truth):.2f} dB')
