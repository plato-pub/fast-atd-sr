"""Shared by check.py and bench.py: building a model with flags, the test images, forced sort orders, PSNR and a dtype count."""
import collections, pathlib, sys
import numpy as np, torch
from PIL import Image
from safetensors.torch import load_file
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src/fast')]
import atd_arch as fast  # noqa: E402

sys.path.insert(0, str(ROOT / 'src/official'))
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('official_arch', ROOT / 'src/official/atd_arch.py')
official = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(official)

# The official x4 settings (options/test/003_ATD_SRx4_finetune.yml at d25fd84).
CONFIG = dict(upscale=4, img_size=64, embed_dim=210, depths=[6] * 6, num_heads=[6] * 6, window_size=16, category_size=256,
              num_tokens=128, reducted_dim=20, convffn_kernel_size=5, img_range=1., mlp_ratio=2, upsampler='pixelshuffle')
WEIGHTS = ROOT / 'weights/4xNomosWebPhoto_atd.safetensors'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False)


def parse_opt(text):
    """'O1,O3' or 'O1-O3' or 'all' or '' -> a set of flag names."""
    out = set()
    for part in filter(None, (text or '').replace(' ', '').split(',')):
        if part == 'all':
            out |= {f'O{i}' for i in range(1, 11)}
        elif part.endswith('-C'):     # a CUDA variant, e.g. K1-C or O9-C: one flag, not a range
            out.add(part)
        elif '-' in part:
            a, b = (int(p.lstrip('O')) for p in part.split('-'))
            out |= {f'O{i}' for i in range(a, b + 1)}
        else:
            out.add(part)
    return out


def build(opt=None, device=DEVICE, weights=WEIGHTS):
    """The official model (opt None) or the fast model with the given flags, on the device, with the weights loaded."""
    arch = official if opt is None else fast
    if opt is not None:
        fast.OPT.clear(); fast.OPT.update(opt)
    net = arch.ATD(**CONFIG)
    net.load_state_dict(load_file(str(weights)), strict=True)
    net = net.to(device).eval()
    if opt and 'O1' in opt:
        # O1: fp16, except the last block's conv and the final LayerNorm (see ATDB.forward and ATD.forward_features).
        net.half(); net.layers[-1].conv.float(); net.norm.float()
    return net


def dtype_of(net):
    return next(net.parameters()).dtype


def image(name, crop=None):
    a = np.asarray(Image.open(ROOT / 'samples' / name).convert('RGB'))
    if crop:
        a = a[crop[0], crop[1]]
    return torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float().div(255)


TILE = (slice(200, 648), slice(150, 598))  # the benchmark tile: rows 200-647, columns 150-597 of knitter_input.png


class SortOrders:
    """Record the category sort orders of one run, then replay them in another, so rounding cannot flip a category and send two
    runs down different groupings (docs/learning/atd-reading-notes.md, section 5)."""
    def __init__(self):
        self.orders, self.mode, self.i, self.real = [], None, 0, torch.sort

    def _sort(self, v, dim=-1, stable=False):
        if self.mode == 'play':
            idx = self.orders[self.i].view(v.shape); self.i += 1
            return torch.gather(v, -1, idx), idx
        r = self.real(v, dim=dim, stable=stable)
        if self.mode == 'rec':
            self.orders.append(r[1])
        return r

    def run(self, mode, net, x):
        self.mode, self.i = mode, 0
        torch.sort = self._sort
        try:
            return net(x)
        finally:
            torch.sort, self.mode = self.real, None


def psnr(a, b):
    """PSNR of two images with values from 0 to 1, compared in fp32 after clipping."""
    mse = ((a.float().clamp(0, 1) - b.float().clamp(0, 1)) ** 2).mean().item()
    return float('inf') if mse == 0 else 10 * np.log10(1 / mse)


class DtypeCount(TorchDispatchMode):
    """Count the matrix multiplies and convolutions of one run by their output dtype."""
    OPS = ('mm', 'bmm', 'addmm', 'baddbmm', 'convolution', 'linear', 'matmul')

    def __init__(self):
        super().__init__(); self.count = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        if name in self.OPS and isinstance(out, torch.Tensor):
            self.count[(name, str(out.dtype).replace('torch.', ''))] += 1
        return out
