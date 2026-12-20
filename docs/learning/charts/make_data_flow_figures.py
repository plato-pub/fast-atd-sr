"""Draw the pictures in docs/learning/charts/, which show how atd.py and infer.py move image data around.

Run from the repository's top folder:

    .venv/bin/python docs/learning/charts/make_data_flow_figures.py

The pictures use the painting in samples/knitter_input.png. Most of them follow the example in the comments of atd.py:
a photo 40 pixels high and 60 wide. Here that photo is the girl's face: a 300 by 200 pixel area of the painting,
shrunk five times. The model pads it to 48 by 64 pixels and enlarges it four times.
"""
import colorsys
import pathlib
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'docs/learning/code'))
import atd  # noqa: E402  (the path above must be set first)

OUT = pathlib.Path(__file__).parent
Z = 8                                # display zoom for the 48 by 64 example: each pixel becomes an 8 by 8 square
WHITE, GREY, RED = (255, 255, 255), (150, 150, 150), (220, 40, 40)
BLUE_ = (40, 90, 220)


# ---- Drawing helpers --------------------------------------------------------------------------------------------

def pic(a, z=Z):
    """Turn an array (height, width, 3) of values from 0 to 1 into a picture, each pixel enlarged z times."""
    a = np.clip(np.asarray(a, dtype=np.float64), 0, 1)
    img = Image.fromarray((a * 255).round().astype(np.uint8))
    return img.resize((img.width * z, img.height * z), Image.NEAREST)


def titled(img, text, size=17):
    """Put a title above a picture."""
    lines = text.split('\n')
    # Make the picture wider if the longest line of the title needs more room.
    width = max([img.width] + [int(ImageDraw.Draw(img).textlength(t, font_size=size)) + 6 for t in lines])
    out = Image.new('RGB', (width, img.height + 8 + 22 * len(lines)), WHITE)
    d = ImageDraw.Draw(out)
    for i, line in enumerate(lines):
        d.text((2, 2 + 22 * i), line, fill=(0, 0, 0), font_size=size)
    out.paste(img, (0, out.height - img.height))
    return out


def side(*imgs, gap=24):
    """Place pictures side by side, aligned at the top."""
    out = Image.new('RGB', (sum(i.width for i in imgs) + gap * (len(imgs) - 1), max(i.height for i in imgs)), WHITE)
    x = 0
    for i in imgs:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out


def stack(*imgs, gap=24):
    """Place pictures one above the other, aligned on the left."""
    out = Image.new('RGB', (max(i.width for i in imgs), sum(i.height for i in imgs) + gap * (len(imgs) - 1)), WHITE)
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height + gap
    return out


def windows_grid(img, z=Z, step=16, colour=WHITE, width=2, numbers=True):
    """Draw the 16 by 16 window borders on a zoomed picture, and number the windows in reading order."""
    d = ImageDraw.Draw(img)
    for x in range(0, img.width + 1, step * z):
        d.line([(x, 0), (x, img.height)], fill=colour, width=width)
    for y in range(0, img.height + 1, step * z):
        d.line([(0, y), (img.width, y)], fill=colour, width=width)
    if numbers:
        cols = img.width // (step * z)
        for i in range((img.height // (step * z)) * cols):
            d.text(((i % cols) * step * z + 6, (i // cols) * step * z + 4), str(i), fill=colour, font_size=20,
                   stroke_width=2, stroke_fill=(0, 0, 0))
    return img


def colours(n):
    """n clearly different colours, spread around the colour wheel."""
    return np.array([colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.65, 0.95) for i in range(n)])


def heat(a):
    """Colour a 2-D array from dark purple (lowest) through orange to pale yellow (highest)."""
    a = np.asarray(a, dtype=np.float64)
    a = (a - a.min()) / (np.ptp(a) or 1)
    stops = np.array([[0.05, 0.05, 0.3], [0.85, 0.35, 0.1], [1.0, 0.95, 0.6]])
    lo = np.clip((a * 2).astype(int), 0, 1)
    f = (a * 2 - lo)[..., None]
    return stops[lo] * (1 - f) + stops[lo + 1] * f


def diverging(a):
    """Colour a 2-D array blue below zero and red above, white at zero, with the same scale on both sides."""
    a = np.asarray(a, dtype=np.float64) / (np.abs(a).max() or 1)
    blue, red = np.array([0.15, 0.3, 0.8]), np.array([0.85, 0.15, 0.1])
    w = np.abs(a)[..., None]
    return np.where(a[..., None] < 0, 1 - w * (1 - blue), 1 - w * (1 - red))


def save(img, name):
    img.save(OUT / name)
    print(name, img.size)


# ---- The data ---------------------------------------------------------------------------------------------------

painting = Image.open(ROOT / 'samples/knitter_input.png').convert('RGB')
face = np.asarray(painting.crop((225, 150, 525, 350)).resize((60, 40), Image.LANCZOS), dtype=np.float64) / 255
x = torch.from_numpy(face).permute(2, 0, 1)[None].float()               # shape 1 by 3 colours by 40 by 60
H, W = 48, 64

# The model, in 32-bit numbers on the processor. Hooks record what some steps receive or produce during one run.
net = atd.load(ROOT / 'weights/4xNomosWebPhoto_atd.safetensors')
seen = {}
first = [b.residual_group.layers[0] for b in net.layers]
for b in (0, 5):
    # Instance normalisation in the first layer of a block receives that layer's similarity table, transposed.
    first[b].norm3.register_forward_pre_hook(lambda m, a, b=b: seen.__setitem__(f'sim{b}', a[0][0].t().clone()))
# The depthwise convolution in the very first layer receives the feed-forward network's channels-first table.
first[0].convffn.dwconv.depthwise_conv.register_forward_pre_hook(lambda m, a: seen.__setitem__('ffn', a[0][0].clone()))
# The LayerNorm after the first convolution produces the token table: one row per pixel, 210 channels.
net.patch_embed.norm.register_forward_hook(lambda m, a, o: seen.__setitem__('tokens', o.clone()))
# The last convolution produces the enlarged image before the padding is cropped off.
net.conv_last.register_forward_hook(lambda m, a, o: seen.__setitem__('uncropped', o[0].clone()))
with torch.no_grad():
    result = net(x)[0].permute(1, 2, 0).numpy()                        # 160 by 240 by 3

# The same mirror padding as ATD.forward.
padded = torch.cat([x, x.flip(2)], 2)[:, :, :H]
padded = torch.cat([padded, padded.flip(3)], 3)[:, :, :, :W]
pad_img = padded[0].permute(1, 2, 0)                                    # 48 by 64 by 3 colours


# ---- 1. Tiles (infer.py, tiled) ---------------------------------------------------------------------------------

def tiles_figure():
    full = np.asarray(painting, dtype=np.float64) / 255
    h, w, tile, pad, half = full.shape[0], full.shape[1], 384, 32, 2      # the figure shows the painting at half size
    small = painting.resize((w // half, h // half), Image.LANCZOS)
    d = ImageDraw.Draw(small)
    cs = (colours(6) * 255).astype(int)
    n = 0
    for t in range(0, h, tile):
        for l in range(0, w, tile):
            b, r = min(t + tile, h), min(l + tile, w)
            d.rectangle([l // half, t // half, r // half - 1, b // half - 1], outline=tuple(cs[n]), width=4)
            d.text((l // half + 8, t // half + 6), f'tile {n}', fill=tuple(cs[n]), font_size=20, stroke_width=2,
                   stroke_fill=(0, 0, 0))
            n += 1
    # Tile 3 (top edge 384, left edge 384) with its 32 extra pixels on each side that stay inside the image.
    t, l = 384, 384
    t0, l0, b, r = t - pad, l - pad, min(t + tile, h), min(l + tile, w)
    d.rectangle([l0 // half, t0 // half, w // half - 1, min(b + pad, h) // half - 1], outline=WHITE, width=2)
    piece = painting.crop((l0, t0, w, min(b + pad, h)))
    piece = piece.resize((piece.width // half, piece.height // half), Image.LANCZOS)
    dp = ImageDraw.Draw(piece)
    dp.rectangle([(l - l0) // half, (t - t0) // half, (r - l0) // half - 1, (b - t0) // half - 1],
                 outline=tuple(cs[3]), width=4)
    save(side(titled(small, 'The painting, 736 by 981 pixels, in 6 tiles of up to\n384 by 384. White: the area tile 3 reads,'
                            ' with context.'),
              titled(piece, 'What tile 3 reads: 384 wide by 448 high.\nOnly the coloured part is kept; the rest is context.')),
         'flow-01-tiles.png')


# ---- 2. Mirror padding (ATD.forward) ----------------------------------------------------------------------------

def padding_figure():
    a = pic(face)
    b = pic(pad_img)
    d = ImageDraw.Draw(b)
    d.rectangle([0, 40 * Z, W * Z - 1, H * Z - 1], outline=(255, 0, 255), width=3)
    d.rectangle([60 * Z, 0, W * Z - 1, H * Z - 1], outline=(255, 0, 255), width=3)
    save(side(titled(a, 'The example photo: 40 high by 60 wide\n(the face, shrunk five times)'),
              titled(b, 'Padded to 48 by 64 by mirroring. The pink bands\nare the bottom and right edges, reflected.')),
         'flow-02-padding.png')


# ---- 3. The token table (ATD.forward: the image becomes one row per pixel) --------------------------------------

def tokens_figure():
    # Left: the padded image, with image rows 0 and 1 outlined.
    b = pic(pad_img)
    d = ImageDraw.Draw(b)
    d.rectangle([0, 0, W * Z - 1, Z - 1], outline=RED, width=2)
    d.rectangle([0, Z, W * Z - 1, 2 * Z - 1], outline=BLUE_, width=2)
    # Right: the first 136 rows of the real token table, 210 channels each, with each pixel's colour beside its row.
    t = seen['tokens'][:136].numpy()                                    # 136 pixels by 210 channels
    rz = 3
    table = pic(diverging(t), z=1).resize((210 * 2, 136 * rz), Image.NEAREST)
    swatch = pic(pad_img.reshape(-1, 3)[:136].numpy()[:, None], z=1).resize((24, 136 * rz), Image.NEAREST)
    left = 200
    out = Image.new('RGB', (left + 24 + 6 + table.width, table.height), WHITE)
    out.paste(swatch, (left, 0))
    out.paste(table, (left + 30, 0))
    d = ImageDraw.Draw(out)
    for (r0, r1), colour, text in (((0, 64), RED, 'image row 0:\ntable rows 0 to 63'),
                                   ((64, 128), BLUE_, 'image row 1:\ntable rows 64 to 127')):
        y0, y1 = r0 * rz + 2, r1 * rz - 2
        d.line([(left - 8, y0), (left - 8, y1)], fill=colour, width=4)
        d.multiline_text((4, (y0 + y1) // 2 - 18), text, fill=colour, font_size=15, spacing=4)
    d.text((4, 128 * rz - 2), 'image row 2 ...', fill=(0, 0, 0), font_size=13)
    save(side(titled(b, 'The padded image, 48 by 64.\nRed: image row 0; blue: image row 1.'),
              titled(out, 'The token table: one row per pixel, 210 channels across\n(red: positive, blue: negative). '
                          'First 136 of 3,072 rows;\nthe narrow strip is each pixel\'s colour.')),
         'flow-03-token-table.png')


# ---- 4. partition and unpartition -------------------------------------------------------------------------------

def partition_figure():
    a = windows_grid(pic(pad_img))
    win = atd.partition(pad_img, H, W)                                  # 12 windows by 256 pixels by 3 colours
    back = atd.unpartition(win, H, W)
    assert torch.equal(back, pad_img)
    # The windows pulled apart, still in their places.
    gap = 10
    apart = Image.new('RGB', (4 * 16 * Z + 3 * gap, 3 * 16 * Z + 2 * gap), WHITE)
    for i in range(12):
        tile = windows_grid(pic(win[i].reshape(16, 16, 3)), numbers=False)
        ImageDraw.Draw(tile).text((6, 4), str(i), fill=WHITE, font_size=20, stroke_width=2, stroke_fill=(0, 0, 0))
        apart.paste(tile, ((i % 4) * (16 * Z + gap), (i // 4) * (16 * Z + gap)))
    # The result of partition: each window's 256 pixels as one row, in reading order within the window.
    table = pic(win.numpy().repeat(12, 0).repeat(2, 1), z=1)
    table = side(table, Image.new('RGB', (30, table.height), WHITE), gap=0)
    for i in range(12):
        ImageDraw.Draw(table).text((516, i * 12 - 3), str(i), fill=(0, 0, 0), font_size=12)
    save(stack(side(titled(a, 'partition, input: the image, 48 by 64,\nwith its 12 windows of 16 by 16'),
                    titled(apart, 'The 12 windows taken apart,\nnumbered in reading order')),
               titled(table, 'partition, output: 12 windows by 256 pixels. Each row is one window, read row by row\n'
                             '(16 pixels, then the next 16, and so on). unpartition turns this back into the image,'
                             ' exactly.', size=15)),
         'flow-04-partition.png')


# ---- 5. The shift and its mask (Layer.forward and shift_mask) -------------------------------------------------

def shift_figure():
    rolled = torch.roll(pad_img, (-8, -8), (0, 1))
    a = windows_grid(pic(rolled))
    d = ImageDraw.Draw(a)
    d.rectangle([0, 40 * Z, W * Z - 1, H * Z - 1], outline=(255, 0, 255), width=3)
    d.rectangle([56 * Z, 0, W * Z - 1, H * Z - 1], outline=(255, 0, 255), width=3)
    lab = lambda L: (torch.arange(L) >= L - 16).long() + (torch.arange(L) >= L - 8).long()
    region = (lab(H)[:, None] * 3 + lab(W)[None]).numpy()
    rp = windows_grid(pic(colours(9)[region]), colour=(0, 0, 0), numbers=False)
    dr = ImageDraw.Draw(rp)
    for v in range(9):
        ys, xs = np.nonzero(region == v)
        dr.text((int(xs.mean()) * Z - 6, int(ys.mean()) * Z - 10), str(v), fill=(0, 0, 0), font_size=22)
    mask = atd.shift_mask(H, W, 8)[:, 0]                                # 12 windows by 256 by 256
    # Bottom row: window 11 (bottom right of the rolled image), two pixels in it, and its 256 by 256 mask.
    z2 = 12
    win = rolled[32:48, 48:64].numpy()                                  # 16 by 16 by 3 colours
    wreg = region[32:48, 48:64]
    tint = 0.55 * win + 0.45 * colours(9)[wreg]
    w0 = pic(tint, z=z2)
    d0 = ImageDraw.Draw(w0)
    for v in np.unique(wreg):
        ys, xs = np.nonzero(wreg == v)
        d0.text((int(xs.mean()) * z2, int(ys.mean()) * z2 - 4), str(v), fill=(0, 0, 0), font_size=22,
                stroke_width=2, stroke_fill=WHITE)
    def pixel_view(y, x, colour):
        allowed = wreg == wreg[y, x]
        img = pic(np.where(allowed[..., None], win, 0.12 + 0.15 * win), z=z2)
        ImageDraw.Draw(img).rectangle([x * z2 - 2, y * z2 - 2, (x + 1) * z2 + 1, (y + 1) * z2 + 1], outline=colour, width=4)
        return img, int(allowed.sum())
    pa, na = pixel_view(2, 3, RED)
    pb, nb = pixel_view(12, 13, BLUE_)
    mat = pic((mask[11] == 0).float().numpy()[..., None].repeat(3, 2), z=1).convert('RGB')
    canvas = Image.new('RGB', (mat.width + 120, mat.height + 30), WHITE)
    canvas.paste(mat, (110, 0))
    dc = ImageDraw.Draw(canvas)
    dc.rectangle([110, 0, 110 + mat.width - 1, mat.height - 1], outline=GREY, width=1)
    for row, colour, text in ((2 * 16 + 3, RED, 'red pixel\n(row 35)'), (12 * 16 + 13, BLUE_, 'blue pixel\n(row 205)')):
        dc.line([(104, row), (110 + mat.width + 6, row)], fill=colour, width=3)
        dc.multiline_text((2, row - 16), text, fill=colour, font_size=13, spacing=2)
    dc.text((110, mat.height + 6), 'columns: the 256 pixels it might attend to', fill=(0, 0, 0), font_size=13)
    save(stack(side(titled(a, 'Shifted layers roll the image up and left by 8.\nPink: the rows and columns that wrapped'
                              ' round.'),
                    titled(rp, 'The 9 regions the mask keeps apart\n(0: never wrapped; 8: wrapped both ways).')),
               side(titled(w0, 'Window 11 holds pixels\nof 4 regions.', size=15),
                    titled(pa, f'The red pixel (region 4) may\nattend to {na} of the 256.', size=15),
                    titled(pb, f'The blue pixel (region 8) may\nattend to {nb} of the 256.', size=15),
                    titled(canvas, "Window 11's mask: one row per pixel\n(white: allowed, black: blocked).", size=15),
                    gap=20)),
         'flow-05-shift-and-mask.png')


# ---- 6. Token dictionary attention: how similar each pixel is to a token ----------------------------------------

def similarity_figure():
    sim = seen['sim0']
    top = torch.bincount(sim.argmax(-1), minlength=128).argsort(descending=True)[:4]
    maps = [titled(pic(heat(sim[:, t].view(H, W).numpy()), z=4), f'Token {int(t)}') for t in top]
    save(titled(side(*maps), 'Block 1, layer 1: the weight each pixel gives to the four tokens that most pixels match'
                             ' best\n(dark purple: low, pale yellow: high). Each row of the similarity table sums to 1'
                             ' over all 128 tokens.', size=15),
         'flow-06-dictionary-similarity.png')


# ---- 7. Categories, the sort and the groups (Layer.forward, category attention) ----------------------------------

def categories_figure():
    panels = []
    faded = 0.12 + 0.18 * pad_img.numpy().mean(-1, keepdims=True)      # the photo, dark and grey, as a background
    for b in (0, 5):
        sim = seen[f'sim{b}']                                           # 3,072 pixels by 128 tokens
        cat = sim.argmax(-1)
        idx = torch.sort(cat, stable=True)[1]
        group = torch.empty_like(idx)
        group[idx] = torch.arange(H * W) // 256                         # which group each pixel was put in
        used = len(cat.unique())
        cmap = pic(colours(128)[cat.view(H, W).numpy()])
        # One small map per group: the group's 256 pixels in their real colours, everything else dark grey.
        minis = []
        for g in range(12):
            members = (group == g).view(H, W).numpy()
            img = np.where(members[..., None], pad_img.numpy(), faded)
            ncat = len(cat[group == g].unique())
            rows = np.nonzero(members.any(1))[0]
            print(f'block {b + 1} group {g}: {ncat} categories, image rows {rows.min()}-{rows.max()}')
            minis.append(titled(pic(img, z=3), f'group {g}: {ncat} categor{"y" if ncat == 1 else "ies"}', size=14))
        grid = stack(*[side(*minis[r * 4:(r + 1) * 4], gap=10) for r in range(3)], gap=8)
        print(f'block {b + 1}: {used} categories used')
        panels.append(side(titled(cmap, f'Block {b + 1}, layer 1: each pixel coloured by its category\n'
                                        f'(its best token; {used} of the 128 are used; colours are arbitrary)'),
                           titled(grid, 'Where each group\'s 256 pixels are (in colour; the rest is dark)')))
    save(stack(*panels, gap=40), 'flow-07-categories.png')


# ---- 8. The relative position bias (Layer.forward, window attention) ---------------------------------------------

def bias_figure():
    table = first[0].attn_win.relative_position_bias_table.detach()     # 961 offsets by 6 heads
    heads = [titled(pic(diverging(table[:, h].view(31, 31).numpy()), z=5), f'Head {h + 1}') for h in range(6)]
    rpi = net.relative_position_index_SA.view(-1)
    bias = table[rpi].view(256, 256, 6).permute(2, 0, 1)                # 6 heads by 256 by 256
    q = 8 * 16 + 8                                                      # the pixel in row 8, column 8 of a window
    one = titled(pic(diverging(bias[0, q].view(16, 16).numpy()), z=10), 'Head 1, for the pixel in row 8,\ncolumn 8'
                                                                         ' (outlined): the bias it adds\nto its score'
                                                                         ' with every other pixel')
    ImageDraw.Draw(one).rectangle([80, one.height - 160 + 80, 89, one.height - 160 + 89], outline=(0, 0, 0), width=2)
    full = titled(pic(diverging(bias[0].numpy()), z=1), 'Head 1, all 256 by 256 pairs\nof a window (65,536 lookups)')
    save(stack(titled(side(*heads, gap=12), 'Block 1, layer 1: the learned table, 31 by 31 offsets for each head (red:'
                                             ' raises the score, blue: lowers it). The centre is "same pixel".', size=15),
               side(one, full)),
         'flow-08-position-bias.png')


# ---- 9. The feed-forward network's channels-first table ---------------------------------------------------------

def ffn_figure():
    f = seen['ffn']                                                     # 420 channels by 48 by 64
    table = f.reshape(420, -1)                                          # the same numbers as 420 by 3,072
    # Each channel (row) gets its own colour scale, so that a few large values do not hide the rest.
    rows = table[:96, :384].numpy()
    rows = (rows - rows.min(1, keepdims=True)) / np.ptp(rows, 1, keepdims=True).clip(1e-6)
    t = pic(heat(rows), z=2)
    chans = [pic(heat(f[c].numpy()), z=3) for c in range(8)]
    save(stack(titled(t, 'After the first linear layer: a table of 420 channels by 3,072 pixels (the first 96 channels and'
                         ' 384 pixels shown).\nEach row is one channel, with its own colour scale; pixels run along it in reading order,'
                         ' 64 to an image row.', size=15),
               titled(stack(side(*chans[:4], gap=12), side(*chans[4:], gap=12), gap=12),
                      'The same rows read as 48 by 64 images, with no copying: channels 1 to 8. This is the layout the'
                      ' 5 by 5 convolution needs.', size=15)),
         'flow-09-ffn-channels.png')


# ---- 10. Enlarging and cropping (ATD.forward) -------------------------------------------------------------------

def output_figure():
    un = seen['uncropped'].permute(1, 2, 0).numpy() + net.mean[0].permute(1, 2, 0).numpy()
    a = pic(un, z=2)
    d = ImageDraw.Draw(a)
    d.rectangle([0, 0, 240 * 2 - 1, 160 * 2 - 1], outline=RED, width=3)
    save(side(titled(pic(face, z=8), 'Input: 40 by 60'),
              titled(a, 'Enlarged four times: 192 by 256, padding\nincluded. Red: the 160 by 240 that is kept.'),
              titled(pic(result, z=2), 'The result: 160 by 240')),
         'flow-10-output.png')


for make in (tiles_figure, padding_figure, tokens_figure, partition_figure, shift_figure, similarity_figure,
             categories_figure, bias_figure, ffn_figure, output_figure):
    make()
