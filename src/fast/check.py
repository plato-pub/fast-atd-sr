"""Correctness of the fast model (src/fast/atd_arch.py) with the given flags, against the official code in fp32, on the parrot.

Run from the repository root:
    .venv/bin/python src/fast/check.py --opt O1
It always also checks the fast model with no flags, which must match the official code exactly.
"""
import argparse
import torch
from common import DtypeCount, SortOrders, build, dtype_of, image, parse_opt, psnr

p = argparse.ArgumentParser()
p.add_argument('--opt', default='', help="flags, e.g. 'O1' or 'O1,O3' or 'O1-O4' or 'all'")
opt = parse_opt(p.parse_args().opt)

x = image('k23_clean_input.png')                                        # 1 by 3 by 128 by 192
truth = image('k23_original.png')
orders = SortOrders()

ref_net = build(None)
ref = orders.run('rec', ref_net, x.to(ref_net.conv_first.weight.device))[0].cpu()
del ref_net

for flags in ([set()] + ([opt] if opt else [])):
    net = build(flags)
    xin = x.to(net.conv_first.weight.device, dtype_of(net))
    with DtypeCount() as dc:
        out = orders.run('play', net, xin)[0].float().cpu()
    free = net(xin)[0].float().cpu()                                     # free-running sort: what a user gets
    name = ','.join(sorted(flags, key=lambda f: ('OKB'.find(f[0]) % 9, int(f[1:]) if f[1:].isdigit() else 99, f))) or 'no flags'
    print(f'{name}: finite {torch.isfinite(out).all().item()}; vs official fp32 (forced sort order) {psnr(out, ref):.1f} dB; '
          f'vs original photo, free-running sort {psnr(free, truth):.2f} dB (official {psnr(ref, truth):.2f} dB)')
    print('   matrix multiplies and convolutions by output dtype: '
          + ', '.join(f'{k[0]} {k[1]}: {v}' for k, v in sorted(dc.count.items())))
    del net
