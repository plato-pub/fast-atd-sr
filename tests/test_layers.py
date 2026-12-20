"""Every window-attention kernel (K1, K1.Mn, K1.Rn) against the official window-attention path, one layer at a time, on real
layer inputs: the parrot through the model, blocks 1 and 6, an unshifted and a shifted layer of each.
Passes if each kernel's output has an SNR of at least 100 dB in fp32 and 55 dB in fp16 against the official fp32 path
(measured: 127-130 dB and 67-74 dB).
Run from the repository root:  .venv/bin/python -m unittest discover -s tests -v"""
import pathlib, sys, unittest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/fast'))
import atd_arch as fast  # noqa: E402
from common import WEIGHTS, build, image  # noqa: E402
from kernels import K1M_VERSIONS, K1R_VERSIONS, window_attention, window_attention_mma  # noqa: E402

DEV = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else None
if DEV == 'cuda':                                          # an NVIDIA GPU runs K1's CUDA version
    from kernels_cuda import window_attention as window_attention_c  # noqa: E402
    KERNELS = {'K1-C': window_attention_c}
else:
    KERNELS = {'K1': window_attention}
    KERNELS.update({n: (lambda *x, d=d: window_attention_mma(*x, defines=d)) for n, d in K1M_VERSIONS.items()})
    KERNELS.update({n: (lambda *x, d=d: window_attention(*x, defines=d)) for n, d in K1R_VERSIONS.items()})
BAR = {torch.float32: 100.0, torch.float16: 55.0}


@unittest.skipUnless(DEV, 'needs the Apple GPU or an NVIDIA GPU')
@unittest.skipUnless(WEIGHTS.exists(), f'needs the checkpoint {WEIGHTS.name} in weights/ (see README)')
class WindowKernelsOnRealLayers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_grad_enabled(False)
        net = build(set())
        cls.grab = {}
        hooks = []
        for bi in (0, 5):
            for li in (0, 1):                    # layer 0: no shift; layer 1: shifted
                layer = net.layers[bi].residual_group.layers[li]
                hooks.append(layer.register_forward_hook(lambda m, a, o, k=(bi, li): cls.grab.setdefault(k, (m, a)) and None))
        net(image('k23_clean_input.png').to(DEV))
        for h in hooks:
            h.remove()

    def test_kernels_match_official(self):
        for (bi, li), (layer, (xin, td, x_size, params)) in sorted(self.grab.items()):
            h, w = x_size
            b, n, c = xin.shape
            qkv = layer.wqkv(layer.norm1(xin))
            s = layer.shift_size
            q4 = qkv.reshape(b, h, w, 3 * c)
            win = fast.window_partition(torch.roll(q4, (-s, -s), (1, 2)) if s else q4, 16).view(-1, 256, 3 * c)
            a = layer.attn_win
            proj, a.proj = a.proj, torch.nn.Identity()            # the official path without its output projection
            ref = a(win, rpi=params['rpi_sa'], mask=params['attn_mask'] if s else None)
            a.proj = proj
            ref = fast.window_reverse(ref.view(-1, 16, 16, c), 16, h, w)
            ref = (torch.roll(ref, (s, s), (1, 2)) if s else ref).reshape(b, n, c)
            for kname, kern in KERNELS.items():
                for dt in (torch.float32, torch.float16):
                    with self.subTest(kernel=kname, block=bi + 1, layer=li + 1, dtype=dt):
                        out = kern(qkv.to(dt), h, w, a.num_heads, s, a.scale, a.relative_position_bias_table).float()
                        snr = 10 * torch.log10(ref.pow(2).mean() / (out - ref).pow(2).mean()).item()
                        self.assertGreaterEqual(snr, BAR[dt], f'{kname} block {bi + 1} layer {li + 1} {dt}: SNR {snr:.1f} dB')


if __name__ == '__main__':
    unittest.main()
