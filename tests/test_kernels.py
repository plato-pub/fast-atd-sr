"""Unit tests for the kernels and the attention rewrites: K1 and its versions, K2, K3, K4 and its versions, and sdpa_padded
(O9 and O10).

Each is compared with a float64 reference computed on the CPU by the official code itself (official WindowAttention, with
torch.roll, window_partition, calculate_mask and window_reverse around it). Exactly equal bits are not possible: the kernels add
in a different order, and so do PyTorch's own routes. So each test asks two things:
  1. the result is close to the float64 reference (fp32: max error below 1e-5 of the output's peak);
  2. its error is no worse than PyTorch's own computation at the same precision (the official code run in fp32 or fp16 on the
     GPU), with a margin of 2x.
Inputs: seeded random tensors, plus scaled-up ones that make the scores large (the softmax must subtract the row maximum), on
images of several window counts (including non-square), batch 1 and 2, with and without the shift, and a non-contiguous qkv.

Run from the repository root:  .venv/bin/python -m unittest discover -s tests -v
"""
import copy, importlib.util, pathlib, sys, types, unittest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/fast'))
import kernels, atd_arch as fast  # noqa: E402

# The device under test: the Apple GPU runs the Metal kernels (kernels.py, flags K1-K4); an NVIDIA GPU runs their CUDA
# versions (kernels_cuda.py, flags K1-C to K4-C) against the same references and bars.
DEV = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else None
if DEV == 'cuda':
    import kernels_cuda as K  # noqa: E402
    SUFFIX = '-C'
else:
    K, SUFFIX = kernels, ''
GPU = unittest.skipUnless(DEV, 'needs the Apple GPU or an NVIDIA GPU')

_spec = importlib.util.spec_from_file_location('official_arch', ROOT / 'src/official/atd_arch.py')
official = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(official)

WS, HEADS, D = 16, 6, 35
C = HEADS * D
torch.manual_seed(0)
_attn = official.WindowAttention(C, (WS, WS), HEADS)       # random position-bias table, like a trained one in scale
with torch.no_grad():
    _attn.relative_position_bias_table.normal_(0, 1.0)
_rpi = official.ATD.calculate_rpi_sa(types.SimpleNamespace(window_size=WS))
SCALE = _attn.scale


def reference(qkv, h, w, shift, dtype=torch.float64, device='cpu'):
    """The official window-attention path without its output projection, in the given precision and device."""
    a = _attn.to(device, dtype)
    proj, a.proj = a.proj, torch.nn.Identity()
    try:
        b, n, c3 = qkv.shape
        q4 = qkv.to(device, dtype).reshape(b, h, w, c3)
        if shift:
            q4 = torch.roll(q4, (-shift, -shift), (1, 2))
            mask = official.ATD.calculate_mask(types.SimpleNamespace(window_size=WS), (h, w)).to(device, dtype)
        else:
            mask = None
        win = official.window_partition(q4, WS).view(-1, WS * WS, c3)
        y = a(win, rpi=_rpi.to(device), mask=mask)
        y = official.window_reverse(y.view(-1, WS, WS, c3 // 3), WS, h, w)
        if shift:
            y = torch.roll(y, (shift, shift), (1, 2))
        return y.reshape(b, n, c3 // 3)
    finally:
        a.proj = proj
        _attn.to('cpu', torch.float32)


KERNELS = {'K1': kernels.window_attention}
if DEV == 'cuda':
    KERNELS = {'K1-C': K.window_attention}
else:
    KERNELS.update({name: (lambda *x, d=d: kernels.window_attention_mma(*x, defines=d)) for name, d in kernels.K1M_VERSIONS.items()})
    KERNELS.update({name: (lambda *x, d=d: kernels.window_attention(*x, defines=d)) for name, d in {**kernels.K1R_VERSIONS, **kernels.K1Q_VERSIONS}.items()})

CASES = [  # (batch, h, w, input scale)
    (1, 32, 32, 1.0),
    (2, 48, 32, 1.0),
    (1, 32, 64, 4.0),      # large scores
]


def err(x, ref):
    return (x.cpu().double() - ref).abs().max().item()


@GPU
class WindowKernels(unittest.TestCase):
    def check(self, kname, kern, b, h, w, s, shift, dtype, contiguous=True):
        g = torch.Generator().manual_seed(1000 * b + h + w + shift)
        qkv = (torch.randn(b, h * w, 3 * C, generator=g) * s).to(dtype)
        ref = reference(qkv, h, w, shift)
        peak = ref.abs().max().item()
        x = qkv.to(DEV)
        if not contiguous:       # same values, laid out channels-first
            x = x.transpose(1, 2).contiguous().transpose(1, 2)
        out = kern(x, h, w, HEADS, shift, SCALE, _attn.relative_position_bias_table.detach())
        self.assertEqual(out.shape, (b, h * w, C))
        self.assertTrue(torch.isfinite(out).all())
        e = err(out, ref)
        torch_e = err(reference(qkv, h, w, shift, dtype, DEV), ref)     # PyTorch's own error at this precision
        msg = f'{kname} {dtype} b{b} {h}x{w} scale {s} shift {shift}: error {e:.2e}, PyTorch {torch_e:.2e}, peak {peak:.2f}'
        if dtype == torch.float32:
            self.assertLess(e, 1e-5 * peak, msg)
        self.assertLessEqual(e, 2 * torch_e + 1e-7 * peak, msg)
        return e

    def test_against_official(self):
        for kname, kern in KERNELS.items():
            for dtype in (torch.float32, torch.float16):
                for b, h, w, s in CASES:
                    for shift in (0, 8):
                        with self.subTest(kernel=kname, dtype=dtype, b=b, h=h, w=w, s=s, shift=shift):
                            self.check(kname, kern, b, h, w, s, shift, dtype)

    def test_non_contiguous_input(self):
        for kname, kern in KERNELS.items():
            with self.subTest(kernel=kname):
                self.check(kname, kern, 1, 32, 48, 1.0, 8, torch.float32, contiguous=False)

    def test_versions_agree(self):
        """All kernels agree with each other in fp32, to within rounding."""
        g = torch.Generator().manual_seed(7)
        qkv = torch.randn(2, 48 * 32, 3 * C, generator=g).to(DEV)
        outs = {k: f(qkv, 48, 32, HEADS, 8, SCALE, _attn.relative_position_bias_table.detach()).cpu().double() for k, f in KERNELS.items()}
        base = outs[next(iter(KERNELS))]
        for k, o in outs.items():
            with self.subTest(kernel=k):
                self.assertLess((o - base).abs().max().item(), 1e-5 * base.abs().max().item())


@GPU
class SdpaPadded(unittest.TestCase):
    """O9 and O10: attention through scaled_dot_product_attention with heads zero-padded from 35 to 64 channels; O9-C and
    O10-C: the same padded to 40, tested on CUDA only, where they run."""
    def test_against_reference(self):
        g = torch.Generator().manual_seed(3)
        WIDTHS = (64, 40) if DEV == 'cuda' else (64,)
        for (groups, n, with_mask), width, dtype in [(c, wd, dt) for c in ((4, 256, True), (3, 256, False))
                                                     for wd in WIDTHS for dt in (torch.float32, torch.float16)]:
            with self.subTest(groups=groups, mask=with_mask, width=width, dtype=dtype):
                qkv = torch.randn(groups, n, 3 * C, generator=g).to(dtype)
                mask = torch.randn(groups, HEADS, n, n, generator=g).to(dtype) if with_mask else None
                q, k, v = qkv.double().reshape(groups, n, 3, HEADS, D).permute(2, 0, 3, 1, 4)
                att = (q * SCALE) @ k.transpose(-2, -1)
                if with_mask:
                    att = att + mask.double()
                ref = att.softmax(-1) @ v
                out = fast.sdpa_padded(qkv.to(DEV), HEADS, SCALE, mask.to(DEV) if with_mask else None, width=width)
                e = err(out, ref)
                # PyTorch's own attention, written out, at this precision on the GPU
                q2, k2, v2 = qkv.to(DEV).reshape(groups, n, 3, HEADS, D).permute(2, 0, 3, 1, 4)
                a2 = (q2 * SCALE) @ k2.transpose(-2, -1)
                if with_mask:
                    a2 = a2 + mask.to(DEV)
                torch_e = err(a2.softmax(-1) @ v2, ref)
                peak = ref.abs().max().item()
                if dtype == torch.float32:
                    self.assertLess(e, 1e-5 * peak)
                self.assertLessEqual(e, 2 * torch_e + 1e-7 * peak, f'{dtype}: error {e:.2e}, PyTorch {torch_e:.2e}')


@GPU
class FfnKernel(unittest.TestCase):
    """K4 against the official ConvFFN: fc1, GELU, depthwise 5x5 convolution with bias, GELU, residual add, fc2."""
    def run_case(self, b, h, w, dtype, s):
        g = torch.Generator().manual_seed(h * w + b)
        f0 = official.ConvFFN(C, 2 * C, kernel_size=5)
        with torch.no_grad():
            for p in f0.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
        x = (torch.randn(b, h * w, C, generator=g) * s).to(dtype)
        ref = f0.double()(x.double(), (h, w))
        pt = f0.to(DEV, dtype)(x.to(DEV), (h, w))                                 # PyTorch's own, at this precision
        outs = {}
        for flag in ('O7', 'K4' + SUFFIX):
            fast.OPT.clear(); fast.OPT.add(flag)
            try:
                f = fast.ConvFFN(C, 2 * C, kernel_size=5).to(DEV, dtype)
                f.load_state_dict(f0.state_dict())
                outs[flag] = f(x.to(DEV), (h, w))
            finally:
                fast.OPT.clear()
        # fc1 and fc2 run as channels-first matrix multiplies in K4, as in O7. On CUDA that layout alone rounds up to about
        # 2.3x more than the official one in fp32 (the GPU library picks a different algorithm), so there PyTorch's own error
        # is taken as the larger of the official layout's and O7's: the kernel must be no worse than PyTorch with either.
        # On the Apple GPU the bar stays the official layout's alone.
        return ref, pt, outs['K4' + SUFFIX], outs['O7']

    def test_against_official(self):
        # 64 x 64; a batch of 2 at 48 x 80; 37 x 53, not a multiple of the 16-pixel block; inputs large enough that the
        # GELUs work on both sides of zero and far into their tails.
        for dtype in (torch.float32, torch.float16):
            for b, h, w, s in ((1, 64, 64, 1.0), (2, 48, 80, 3.0), (1, 37, 53, 10.0)):
                with self.subTest(dtype=dtype, b=b, h=h, w=w, s=s):
                    ref, pt, k, o7 = self.run_case(b, h, w, dtype, s)
                    e, peak = err(k, ref), ref.abs().max().item()
                    te = max(err(pt, ref), err(o7, ref)) if DEV == 'cuda' else err(pt, ref)
                    msg = f'{dtype} b{b} {h}x{w} s{s}: error {e:.2e}, PyTorch {te:.2e}, peak {peak:.3f}'
                    self.assertEqual(k.shape, ref.shape)
                    self.assertTrue(torch.isfinite(k).all(), msg)
                    if dtype == torch.float32:
                        self.assertLess(e, 1e-5 * peak, msg)
                    self.assertLessEqual(e, 2 * te + 1e-7 * peak, msg)

    def test_middle_alone(self):
        """The fused part alone (GELU, convolution, bias, GELU, add), where fc1 and fc2's rounding does not hide its errors:
        the input is rounded to the test precision first, so kernel and PyTorch start from the same numbers."""
        conv = torch.nn.Sequential(torch.nn.Conv2d(2 * C, 2 * C, 5, padding=2, groups=2 * C), torch.nn.GELU())
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for p in conv.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        for dtype in (torch.float32, torch.float16):
            for h, w, s in ((64, 64, 1.0), (37, 53, 4.0), (16, 16, 0.05), (100, 48, 2.0)):
                with self.subTest(dtype=dtype, h=h, w=w, s=s):
                    h0 = (torch.randn(2 * C, h * w, generator=g) * s).to(dtype)
                    def mid(x, m):
                        a = torch.nn.functional.gelu(x)
                        return a + m(a.view(1, 2 * C, h, w)).view(2 * C, -1)
                    ref = mid(h0.double(), copy.deepcopy(conv).double())
                    pt = mid(h0.to(DEV), copy.deepcopy(conv).to(DEV, dtype))
                    c0 = conv[0]
                    for name, defs in [('K4' + SUFFIX, ())] + (list(kernels.K4_VERSIONS.items()) if DEV == 'mps' else []):
                        k = K.ffn_mid(h0.to(DEV), h, w, c0.weight, c0.bias, defs)
                        e, te, peak = err(k, ref), err(pt, ref), ref.abs().max().item()
                        msg = f'middle {name} {dtype} {h}x{w} s{s}: error {e:.2e}, PyTorch {te:.2e}, peak {peak:.3f}'
                        if dtype == torch.float32:
                            self.assertLess(e, 2e-6 * peak, msg)
                        self.assertLessEqual(e, 2 * te + 1e-7 * peak, msg)



class _RecordSort:
    """Records the official code's torch.sort result, or replays a recorded one (so the GPU run uses the same order: ties among
    equal category ids may be broken differently on another device)."""
    def __init__(self, replay=None):
        self.replay, self.got, self._orig = replay, None, torch.sort

    def __enter__(self):
        def sort(x, *a, **k):
            if self.replay is not None:
                return self.replay[0].to(x.device), self.replay[1].to(x.device)
            self.got = self._orig(x, *a, **k)
            return self.got
        torch.sort = sort
        return self

    def __exit__(self, *e):
        torch.sort = self._orig


def category_reference(qkv, sim, scale_log, dtype=torch.float64, device='cpu', replay=None):
    """The official AC_MSA without its output projection; returns (output, the sort it used)."""
    a = official.AC_MSA(C, None, num_tokens=sim.shape[-1], num_heads=HEADS, category_size=256)
    with torch.no_grad():
        a.logit_scale.fill_(scale_log)
    a.proj = torch.nn.Identity()
    a = a.to(device, dtype)
    n = qkv.shape[1]
    with _RecordSort(replay) as r:
        y = a(qkv.to(device, dtype), sim.to(device, dtype), (1, n))
    return y, (r.got if replay is None else replay)


@GPU
class CategoryKernel(unittest.TestCase):
    """K2 against the official category attention, including pixel counts that are not a multiple of 256 (padded last group)."""
    CASES = [  # (batch, pixels, input scale, log of the learned scale)
        (1, 1024, 1.0, 2.3),        # scale 10, the initial value
        (2, 768, 1.0, 0.5),
        (1, 1000, 1.0, 2.3),        # last group padded with 24 rows
        (1, 300, 2.0, 4.6),         # one full group and one padded with 212 rows; large scores (scale clamped at 100)
        (2, 11737, 1.0, -2.4),      # the edge-test image size, 97 x 121; small scale
    ]

    def test_against_official(self):
        for dtype in (torch.float32, torch.float16):
            for b, n, s, sl in self.CASES:
                with self.subTest(dtype=dtype, b=b, n=n, s=s, scale_log=sl):
                    g = torch.Generator().manual_seed(n + b)
                    qkv = (torch.randn(b, n, 3 * C, generator=g) * s).to(dtype)
                    sim = torch.randn(b, n, 128, generator=g)
                    ref, sort = category_reference(qkv, sim, sl)
                    scale = min(torch.tensor(sl).exp().item(), 100.0)
                    out = K.category_attention(qkv.to(DEV), sort[1].to(DEV), HEADS, scale)
                    self.assertEqual(out.shape, (b, n, C))
                    self.assertTrue(torch.isfinite(out).all())
                    e = err(out, ref)
                    torch_out, _ = category_reference(qkv, sim, sl, dtype, DEV, replay=sort)
                    torch_e = err(torch_out, ref)
                    peak = ref.abs().max().item()
                    msg = f'K2 {dtype} b{b} n{n}: error {e:.2e}, PyTorch {torch_e:.2e}, peak {peak:.2f}'
                    if dtype == torch.float32:
                        # rounding in a score grows with its size, and the learned scale (10-100 here) makes scores 60-600
                        # times larger than window attention's 1/sqrt(35); PyTorch's own fp32 error grows the same way
                        self.assertLess(e, 1e-5 * peak * max(1.0, scale), msg)
                    self.assertLessEqual(e, 2 * torch_e + 1e-7 * peak, msg)

    def test_catches_wrong_order(self):
        """A wrong sort order must fail: the test is not blind to the grouping."""
        g = torch.Generator().manual_seed(5)
        qkv = torch.randn(1, 1024, 3 * C, generator=g)
        sim = torch.randn(1, 1024, 128, generator=g)
        ref, sort = category_reference(qkv, sim, 2.3)
        out = K.category_attention(qkv.to(DEV), sort[1].flip(-1).roll(37, -1).to(DEV), HEADS, 10.0)
        self.assertGreater(err(out, ref), 1e-3 * ref.abs().max().item())


@GPU
class DictionaryKernel(unittest.TestCase):
    """K3 against the official dictionary attention (ATD_CA): its softmax weights, its output, and the argmax AC_MSA takes."""
    def run_case(self, b, n, dtype, scale_init, s):
        g = torch.Generator().manual_seed(n + b)
        a = official.ATD_CA(C, None, num_tokens=128, reducted_dim=20)
        with torch.no_grad():
            for p in a.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
            a.scale.copy_(scale_init)
        x = (torch.randn(b, n, C, generator=g) * s).to(dtype)
        td = torch.randn(b, 128, C, generator=g).to(dtype)
        ref_x, ref_sim = a.double()(x.double(), td.double(), (1, n))
        pt_x, pt_sim = a.to(DEV, dtype)(x.to(DEV), td.to(DEV), (1, n))        # PyTorch's own, at this precision
        fast.OPT.clear(); fast.OPT.add('K3' + SUFFIX)
        try:
            f = fast.ATD_CA(C, None, num_tokens=128, reducted_dim=20).to(DEV, dtype)
            f.load_state_dict(a.state_dict())
            k_x, k_sim = f(x.to(DEV), td.to(DEV), (1, n))
            ids = f.k3_ids
        finally:
            fast.OPT.clear()
        return (ref_x, ref_sim), (pt_x, pt_sim), (k_x, k_sim), ids

    def test_against_official(self):
        for dtype in (torch.float32, torch.float16):
            for b, n, s in ((1, 4096, 1.0), (2, 1000, 3.0), (1, 11737, 0.3)):
                for scale_init in (torch.full((128,), 0.5), torch.linspace(-0.5, 1.5, 128)):   # clamped to 0..1 inside
                    with self.subTest(dtype=dtype, b=b, n=n, s=s, scale=float(scale_init[0])):
                        (rx, rs), (px, ps), (kx, ks), ids = self.run_case(b, n, dtype, scale_init, s)
                        for name, r, pt, k in (('weights', rs, ps, ks), ('output', rx, px, kx)):
                            e, te, peak = err(k, r), err(pt, r), r.abs().max().item()
                            msg = f'{name} {dtype} b{b} n{n}: error {e:.2e}, PyTorch {te:.2e}, peak {peak:.3f}'
                            self.assertTrue(torch.isfinite(k).all(), msg)
                            if dtype == torch.float32:
                                self.assertLess(e, 1e-5 * peak, msg)
                            self.assertLessEqual(e, 2 * te + 1e-7 * peak, msg)
                        # argmax: must equal the float64 one wherever the top two weights are not a near-tie at this precision.
                        # In fp16 the query is rounded before scoring (in PyTorch too) and the token scale multiplies scores by
                        # up to 5.85, so weights carry errors up to about 0.3%: a near-tie is a gap under 1%.
                        top2 = rs.topk(2, -1).values
                        clear = (top2[..., 0] - top2[..., 1]) > (1e-6 if dtype == torch.float32 else 1e-2) * top2[..., 0]
                        same = ids.cpu() == rs.argmax(-1)
                        self.assertTrue(same[clear].all(), f'{(~same[clear]).sum().item()} clear argmaxes differ')
                        self.assertGreater(clear.float().mean().item(), 0.8)
                        # and overall it must pick a different category no more often than PyTorch's own computation does
                        pt_wrong = (ps.argmax(-1).cpu() != rs.argmax(-1)).sum().item()
                        self.assertLessEqual((~same).sum().item(), 2 * pt_wrong + 2)


if __name__ == '__main__':
    unittest.main()
