"""The whole fast model against the official code.
  - Edge cases: an image whose sides are not multiples of 16 (97 x 121, which the model pads) and a batch of 2 (the
    batch-1-only branches of O2, O3 and O7 fall back; the K kernels index by batch). Compared with the official fp32 output,
    sort order forced (docs/learning/atd-reading-notes.md, section 5). Passes at 90 dB without O1 (fp32) and 55 dB with it.
  - Quality: the parrot enlarged by the full stack scores within 0.05 dB of the official code against the original photo,
    with the sort running freely.
Run from the repository root:  .venv/bin/python -m unittest discover -s tests -v"""
import pathlib, sys, unittest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/fast'))
from common import WEIGHTS, SortOrders, build, dtype_of, image, parse_opt, psnr  # noqa: E402
HAS_WEIGHTS = unittest.skipUnless(WEIGHTS.exists(), f'needs the checkpoint {WEIGHTS.name} in weights/ (see README)')

FULL = 'O1-O10,K1,K2,K3,K4'
FULL_C = 'O1-O10,O9-C,O10-C,K1-C,K2-C,K3-C,K4-C'     # the CUDA stack: the -C variants of O9, O10 and the kernels
FLAG_SETS = ['O2-O10', 'K1,K2,K3,K4', FULL] if torch.backends.mps.is_available() else \
    ['O2-O10', 'K1-C,K2-C,K3-C,K4-C', FULL_C] if torch.cuda.is_available() else ['O2-O10', 'O1-O10']


@HAS_WEIGHTS
class EdgeCases(unittest.TestCase):
    def test_odd_size_and_batch(self):
        torch.set_grad_enabled(False)
        x1 = image('k23_clean_input.png', (slice(10, 107), slice(20, 141)))           # 97 x 121
        x2 = torch.cat([x1, image('knitter_input.png', (slice(300, 397), slice(200, 321)))])
        for name, x in [('97x121, batch 1', x1), ('97x121, batch 2', x2)]:
            o = SortOrders()
            ref_net = build(None)
            ref = o.run('rec', ref_net, x.to(ref_net.conv_first.weight.device)).cpu()
            del ref_net
            for flags in FLAG_SETS:
                with self.subTest(case=name, flags=flags):
                    opt = parse_opt(flags)
                    net = build(opt)
                    out = o.run('play', net, x.to(net.conv_first.weight.device, dtype_of(net))).float().cpu()
                    del net
                    self.assertEqual(out.shape, ref.shape)
                    self.assertTrue(torch.isfinite(out).all())
                    bar = 55.0 if 'O1' in opt else 90.0
                    self.assertGreaterEqual(psnr(out, ref), bar, f'{name}, {flags}: {psnr(out, ref):.1f} dB')


@HAS_WEIGHTS
class Quality(unittest.TestCase):
    def test_parrot_against_original(self):
        torch.set_grad_enabled(False)
        x, truth = image('k23_clean_input.png'), image('k23_original.png')
        scores = {}
        for label, opt in (('official', None), ('fast', parse_opt(FLAG_SETS[-1]))):
            net = build(opt)
            scores[label] = psnr(net(x.to(net.conv_first.weight.device, dtype_of(net))).float().cpu(), truth)
            del net
        self.assertGreater(scores['fast'], scores['official'] - 0.05, scores)


if __name__ == '__main__':
    unittest.main()
