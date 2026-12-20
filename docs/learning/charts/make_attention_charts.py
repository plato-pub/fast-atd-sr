"""Draw the attn-*.png charts used by ../gpu-attention-kernel-tutorial.md.

Run from the repository's top folder (needs Pillow, which the PyTorch venv has, and macOS's Verdana font):

    .venv/bin/python docs/learning/charts/make_attention_charts.py

The colours follow the matrix-multiplication charts in this folder.
  attn-*.png  ../gpu-attention-kernel-tutorial.md  generic example: 256 tokens, head size 64
  atd-*.png   ../gpu-attention-kernel-atd-tutorial.md       ATD's window and category attention
"""
import pathlib

from PIL import Image, ImageDraw, ImageFont

OUT = pathlib.Path(__file__).parent
K = 2                                   # draw at twice the size, then shrink, for smooth edges
W = 1100                                # chart width, as in the other charts

WHITE, DARK, MUTED, LINE, GREY = '#ffffff', '#162334', '#5b6878', '#c8d1db', '#ebeff4'
BLUE, LBLUE = '#77aaf5', '#d8e8ff'
ORANGE, LORANGE = '#f8b978', '#ffead3'
GREEN, LGREEN = '#7bd69c', '#d9f6e2'
PURPLE, LPURPLE = '#b6a1e7', '#ece5fb'
RED, LRED = '#ee8a80', '#fde3e0'

FONT = '/System/Library/Fonts/Supplemental/Verdana.ttf'
BOLD = '/System/Library/Fonts/Supplemental/Verdana Bold.ttf'
SYMBOLS = '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'


class Chart:
    def __init__(self, height):
        self.img = Image.new('RGB', (W * K, height * K), WHITE)
        self.d = ImageDraw.Draw(self.img)

    def font(self, size, bold):
        return ImageFont.truetype(BOLD if bold else FONT, int(size * K))

    def box(self, x, y, w, h, fill, outline=None, width=2, r=6):
        self.d.rounded_rectangle([x * K, y * K, (x + w) * K, (y + h) * K], radius=r * K, fill=fill,
                                 outline=outline, width=width * K if outline else 0)

    def text(self, x, y, s, size=16, bold=False, color=DARK, anchor='mm'):
        """Write s centred (mm), left-aligned (lm) or right-aligned (rm) at (x, y).

        Verdana has no arrows and no superscript T, so arrows are drawn with Arial Unicode and 'ᵀ' as a small raised T.
        """
        runs, buf = [], ''
        for ch in s:
            if ch in '→↔↑ᵀ':
                if buf:
                    runs.append((buf, self.font(size, bold), 0))
                    buf = ''
                if ch == 'ᵀ':
                    runs.append(('T', self.font(size * 0.65, bold), -size * 0.35 * K))
                else:
                    runs.append((ch, ImageFont.truetype(SYMBOLS, int(size * K)), 0))
            else:
                buf += ch
        if buf:
            runs.append((buf, self.font(size, bold), 0))
        total = sum(self.d.textlength(t, font=f) for t, f, _ in runs)
        px = x * K - {'l': 0, 'm': total / 2, 'r': total}[anchor[0]]
        for t, f, dy in runs:
            self.d.text((px, y * K + dy), t, font=f, fill=color, anchor='lm')
            px += self.d.textlength(t, font=f)

    def line(self, pts, color=MUTED, width=2):
        self.d.line([(x * K, y * K) for x, y in pts], fill=color, width=width * K)

    def arrow(self, x0, y0, x1, y1, color=MUTED, width=2):
        self.line([(x0, y0), (x1, y1)], color, width)
        # Arrowhead: a small V at the end, for horizontal or vertical arrows.
        if x1 != x0:
            s = 1 if x1 > x0 else -1
            self.line([(x1 - 9 * s, y1 - 6), (x1, y1), (x1 - 9 * s, y1 + 6)], color, width)
        else:
            s = 1 if y1 > y0 else -1
            self.line([(x1 - 6, y1 - 9 * s), (x1, y1), (x1 + 6, y1 - 9 * s)], color, width)

    def grid(self, x, y, cols, rows, cell, fill, gap=2, r=2):
        for i in range(rows):
            for j in range(cols):
                self.box(x + j * (cell + gap), y + i * (cell + gap), cell, cell, fill, r=r)

    def save(self, name):
        self.img.resize((self.img.width // K, self.img.height // K), Image.LANCZOS).save(OUT / name)
        print('wrote', name)


def two_matmuls():
    """Attention is two matrix multiplications with a softmax between them."""
    c = Chart(400)
    u = 0.62                                         # pixels per row or column of the matrices
    top = 95

    def mat(x, w, h, fill, light, name, shape):
        c.box(x, top, w * u, h * u, light, outline=fill)
        c.text(x + w * u / 2, top + h * u / 2, name, 22, True)
        c.text(x + w * u / 2, top + h * u + 22, shape, 14, color=MUTED)

    c.text(W / 2, 30, 'One sequence, one head: S = Q·Kᵀ,  P = softmax(S),  O = P·V', 20, True)
    mat(40, 64, 256, BLUE, LBLUE, 'Q', '256 × 64')
    c.text(100, top + 80, '·', 30, True)
    mat(118, 256, 64, ORANGE, LORANGE, 'Kᵀ', '64 × 256')
    c.text(300, top + 80, '→', 26, True, MUTED)
    mat(320, 256, 256, PURPLE, LPURPLE, 'S → P', '256 × 256 scores')
    c.text(500, top + 80, '·', 30, True)
    mat(518, 64, 256, GREEN, LGREEN, 'V', '256 × 64')
    c.text(578, top + 80, '→', 26, True, MUTED)
    mat(600, 64, 256, GREEN, LGREEN, 'O', '256 × 64')

    x = 700
    c.text(x, 110, 'The scores matrix is 4 × larger', 16, True, anchor='lm')
    c.text(x, 136, 'than Q, K, V or O (256 ÷ 64)', 16, True, anchor='lm')
    c.text(x, 176, 'In general: sequence length ÷ head size,', 15, color=MUTED, anchor='lm')
    c.text(x, 202, 'e.g. 4,096 tokens ÷ 128 channels = 32 ×', 15, color=MUTED, anchor='lm')
    c.text(x, 268, 'Written-out attention stores S,', 15, anchor='lm')
    c.text(x, 294, 'reads it back for softmax, writes P,', 15, anchor='lm')
    c.text(x, 320, 'reads P for the second multiply.', 15, anchor='lm')
    c.save('attn-01-two-matmuls.png')


def key_blocks():
    """Walking the keys in blocks of 32, like inner-dimension tiling."""
    c = Chart(430)
    c.text(140, 34, 'Q · 32 query rows', 18, True)
    c.box(60, 120, 160, 80, BLUE)
    c.text(140, 160, '32 × 64', 16, True, WHITE)
    c.text(140, 225, 'loaded once, kept', 14, color=MUTED)

    c.text(430, 34, 'K and V · 256 keys', 18, True)
    for i in range(8):
        y = 60 + i * 36
        sel = i == 2
        c.box(330, y, 90, 30, ORANGE if sel else LORANGE)
        c.box(440, y, 90, 30, GREEN if sel else LGREEN)
        c.text(550, y + 15, str(i), 14, color=MUTED)
    c.text(375, 365, 'Kᵀ block', 14, color=MUTED)
    c.text(485, 365, 'V block', 14, color=MUTED)
    c.text(430, 395, 'one block of 32 keys at a time', 14, True)

    c.arrow(590, 132, 680, 132)
    c.text(830, 34, 'Per block, in registers', 18, True)
    c.box(700, 90, 110, 84, LPURPLE, outline=PURPLE)
    c.text(755, 120, 'S, P', 18, True)
    c.text(755, 148, '32 × 32', 14, color=MUTED)
    c.arrow(820, 132, 870, 132)
    c.box(880, 90, 160, 84, LGREEN, outline=GREEN)
    c.text(960, 120, 'O += P·V', 18, True)
    c.text(960, 148, '32 × 64', 14, color=MUTED)
    c.text(870, 210, 'S is used and thrown away;', 15, anchor='mm')
    c.text(870, 236, 'only O and two numbers per row survive', 15, anchor='mm')
    c.text(870, 262, '(m: row maximum, l: row sum)', 14, color=MUTED)

    c.box(180, 400 - 10, 0, 0, WHITE)
    c.text(830, 340, 'Matmul walks the inner dimension;', 15, True)
    c.text(830, 366, 'attention walks the keys', 15, True)
    c.save('attn-02-key-blocks.png')


def online_softmax():
    """The worked example: scores 1, 3 | 2, 5."""
    c = Chart(440)
    c.text(W / 2, 30, 'Online softmax: one query, four keys, two blocks', 20, True)
    cols = [(LBLUE, BLUE), (LORANGE, ORANGE)]
    rows = [
        ('scores', '1, 3', '2, 5'),
        ('running max m', '3', '5'),
        ('fix old sums ×', '—', 'e^(3−5) = 0.135'),
        ('weights e^(s−m)', '0.135, 1', '0.050, 1'),
        ('running sum l', '1.135', '1.135×0.135 + 1.050 = 1.203'),
    ]
    x0, cw0, cw = 40, 200, 300
    c.box(x0 + cw0, 60, cw - 8, 36, BLUE)
    c.text(x0 + cw0 + cw / 2 - 4, 78, 'Block 1', 16, True, WHITE)
    c.box(x0 + cw0 + cw, 60, cw - 8, 36, ORANGE)
    c.text(x0 + cw0 + cw * 1.5 - 4, 78, 'Block 2', 16, True, WHITE)
    for i, (name, a, b) in enumerate(rows):
        y = 104 + i * 42
        c.text(x0 + cw0 - 14, y + 17, name, 15, True, anchor='rm')
        c.box(x0 + cw0, y, cw - 8, 34, LBLUE)
        c.text(x0 + cw0 + cw / 2 - 4, y + 17, a, 15)
        c.box(x0 + cw0 + cw, y, cw - 8, 34, LORANGE)
        c.text(x0 + cw0 + cw * 1.5 - 4, y + 17, b, 14)

    # Final weights o / l as bars.
    xb, yb, hmax = 880, 340, 220
    c.text(950, 78, 'o / l', 16, True)
    for i, (wt, col) in enumerate(zip([0.015, 0.112, 0.041, 0.831], [BLUE, BLUE, ORANGE, ORANGE])):
        h = max(3, wt * hmax / 0.831)
        c.box(xb + i * 38, yb - h, 28, h, col, r=3)
        c.text(xb + i * 38 + 14, yb - h - 14, f'{wt:.3f}'.lstrip('0'), 11, color=MUTED)
        c.text(xb + i * 38 + 14, yb + 16, f'v{i + 1}', 13, color=MUTED)
    c.text(W / 2, 360, 'Result = softmax(1, 3, 2, 5) exactly.', 16, True)
    c.text(W / 2, 390, 'Between blocks only m, l and the weighted sum o are kept;', 15, color=MUTED)
    c.text(W / 2, 414, 'a larger new maximum just rescales the old l and o.', 15, color=MUTED)
    c.save('attn-03-online-softmax.png')


def block_steps():
    """The four steps of one key block, and where each piece of data lives."""
    c = Chart(380)
    c.text(W / 2, 30, 'One key block, one SIMD-group (8 query rows × 32 keys)', 20, True)
    steps = [
        ('1', 'S = Q · Kᵀ', '8 steps of 8×8 matrix', 'multiply-accumulate', BLUE, LBLUE),
        ('2', 'S += mask', 'optional mask or bias,', 'read from memory', RED, LRED),
        ('3', 'softmax update', 'row max and sum', 'via SIMD shuffles; rescale O', PURPLE, LPURPLE),
        ('4', 'O += P · V', '32 matrix multiplies', 'into 8 × 64 of O', GREEN, LGREEN),
    ]
    bw, gap, x0 = 230, 32, 40
    for i, (n, title, a, b, col, light) in enumerate(steps):
        x = x0 + i * (bw + gap)
        c.box(x, 70, bw, 150, light, outline=col)
        c.box(x + 12, 82, 30, 30, col, r=15)
        c.text(x + 27, 97, n, 15, True, WHITE)
        c.text(x + bw / 2 + 14, 97, title, 17, True)
        c.text(x + bw / 2, 150, a, 14, color=MUTED)
        c.text(x + bw / 2, 174, b, 14, color=MUTED)
        if i < 3:
            c.arrow(x + bw + 4, 145, x + bw + gap - 4, 145)

    legend = [
        (LBLUE, BLUE, 'Q and K, V blocks: shared memory (loaded by all 128 threads)'),
        (LPURPLE, PURPLE, 'S, P, O, m, l: each thread\'s registers, never written out'),
        (LRED, RED, 'mask: device memory, one value per score'),
    ]
    for i, (light, col, s) in enumerate(legend):
        y = 260 + i * 36
        c.box(200, y, 26, 22, light, outline=col, r=4)
        c.text(240, y + 11, s, 15, anchor='lm')
    c.save('attn-04-block-steps.png')


def row_reduce():
    """Which lane holds which part of an 8 x 8 tile, and how simd_shuffle_xor finds a row's maximum."""
    c = Chart(540)
    c.text(W / 2, 28, 'simd_shuffle_xor: each lane copies a partner\'s value, then keeps the larger', 20, True)

    # Left: an 8 x 8 score tile, each cell labelled with the lane that holds it (layout from get_coord in mma.h).
    owners = {0: BLUE, 1: ORANGE, 8: GREEN, 9: PURPLE}
    cell, x0, y0 = 40, 50, 95
    c.text(x0 + 4 * (cell + 2), 66, 'One 8 × 8 tile of S: lane holding each score', 15, True)
    for r in range(8):
        c.text(x0 - 16, y0 + r * (cell + 2) + cell / 2, str(r), 12, color=MUTED)
        for col in range(8):
            pair = col // 2
            lane = (pair & 1) + 2 * (r & 1) + 4 * ((r >> 1) & 1) + 8 * (pair >> 1) + 16 * (r >> 2)
            fill = owners.get(lane, GREY) if r == 0 else GREY
            c.box(x0 + col * (cell + 2), y0 + r * (cell + 2), cell, cell, fill, r=3)
            c.text(x0 + col * (cell + 2) + cell / 2, y0 + r * (cell + 2) + cell / 2, str(lane), 13, r == 0,
                   WHITE if r == 0 else MUTED)
    c.text(x0 + 4 * (cell + 2), y0 + 8 * (cell + 2) + 18, 'row (query) 0..7 down, key column 0..7 across', 13, color=MUTED)

    # Right: a trace with example scores.
    lanes = [0, 1, 8, 9]
    xs = [640 + i * 110 for i in range(4)]
    for x, ln in zip(xs, lanes):
        c.box(x - 45, 80, 90, 34, owners[ln])
        c.text(x, 97, f'lane {ln}', 14, True, WHITE)
    rows = [
        ('own 2 scores', ['3, 7', '2, 5', '9, 1', '4, 6']),
        ('max of own 2', ['7', '5', '9', '6']),
        ('xor 1: copy from lane ^ 1, keep max (mine | copied)', ['7 | 5 → 7', '5 | 7 → 7', '9 | 6 → 9', '6 | 9 → 9']),
        ('xor 8: copy from lane ^ 8, keep max (mine | copied)', ['7 | 9 → 9', '7 | 9 → 9', '9 | 7 → 9', '9 | 7 → 9']),
    ]
    for i, (name, vals) in enumerate(rows):
        y = 150 + i * 62
        c.text(590, y - 16, name, 13, True, MUTED, anchor='lm')
        for x, v in zip(xs, vals):
            c.box(x - 50, y - 2, 100, 32, LBLUE if i < 2 else LPURPLE, r=4)
            c.text(x, y + 14, v, 13)
    c.text(805, 410, 'All 4 lanes now hold the row maximum, 9.', 15, True)

    c.text(W / 2, 492, 'Every lane runs the same shuffle at once: the 8 rows of the tile are reduced together, with no shared memory.', 14)
    c.text(W / 2, 518, 'Repeated for each of the block\'s 4 tiles, folding into the running maximum. The row sum works the same way.', 14,
           color=MUTED)
    c.save('attn-05-row-reduce.png')

def head_size():
    """Why 35 channels has no fused kernel, and what padding costs."""
    c = Chart(380)
    c.text(W / 2, 30, 'ATD\'s 35 channels per head on 8-wide hardware tiles', 20, True)
    cell = 8

    def row(y, total, label, note):
        c.text(40, y + 18, label, 16, True, anchor='lm')
        x0 = 250
        for j in range(total):
            used = j < 35
            x = x0 + j * (cell + 1) + (j // 8) * 8
            c.box(x, y + 6, cell, 24, BLUE if used else GREY, r=2)
        c.text(x0 + total * (cell + 1) + ((total - 1) // 8) * 8 + 18, y + 18, note, 14, color=MUTED, anchor='lm')

    row(70, 35, '35 (real)', 'not a multiple of 8: no kernel')
    row(130, 40, '40', '5 tiles, 88% useful; not compiled')
    row(190, 64, '64 (what we use)', '8 tiles, 55% useful')
    c.text(W / 2, 270, 'Fused kernels compiled — MLX: 64, 72, 80, 96, 128, 192, 256    PyTorch: 32, 64, 72, 80, 96, 128, 256', 15)
    c.text(W / 2, 306, 'Padding 35 → 64 does 83% more multiplies, yet one layer ran 3× faster (41.9 → 13.7 ms):', 15, color=MUTED)
    c.text(W / 2, 332, 'avoiding the score matrix in memory is worth more than the wasted multiplies.', 15, color=MUTED)
    c.save('atd-04-head-size.png')


def atd_layer():
    """One ATD layer: dictionary attention labels pixels with categories, which decide the groups for category attention."""
    c = Chart(500)
    c.text(W / 2, 28, 'One ATD layer: two ways to group pixels, then the same self-attention', 20, True)

    def box(x, y, w, h, title, sub, col, light, sub2=None):
        c.box(x, y, w, h, light, outline=col)
        c.text(x + w / 2, y + (h / 2 - 10 if sub else h / 2), title, 14, True)
        if sub:
            c.text(x + w / 2, y + h / 2 + 10, sub, 11, color=MUTED)
        if sub2:
            c.text(x + w / 2, y + h / 2 + 26, sub2, 11, color=MUTED)

    box(20, 200, 100, 60, 'pixels', '200,704 × 210', LINE, GREY)
    box(160, 120, 100, 60, 'wqkv', 'q, k, v', BLUE, LBLUE)
    c.line([(120, 230), (140, 230), (140, 150), (155, 150)])
    c.arrow(145, 150, 158, 150)

    # Window attention: group by location.
    y1 = 60
    c.line([(260, 150), (280, 150), (280, y1 + 30), (295, y1 + 30)])
    c.arrow(285, y1 + 30, 298, y1 + 30)
    box(300, y1, 210, 60, 'group by location', '16 × 16 windows', BLUE, LBLUE)
    c.arrow(510, y1 + 30, 540, y1 + 30)
    box(545, y1, 190, 60, 'self-attention', 'fused kernel, 256 × 256', BLUE, LBLUE)
    c.arrow(735, y1 + 30, 757, y1 + 30)
    box(760, y1, 150, 60, 'to image order', 'reshape; then proj', GREEN, LGREEN)

    # Category attention: group by content.
    y2 = 200
    c.line([(280, 150), (280, y2 + 30), (295, y2 + 30)])
    c.arrow(285, y2 + 30, 298, y2 + 30)
    box(300, y2, 210, 60, 'group by category', 'sort, cut into groups of 256', ORANGE, LORANGE)
    c.arrow(510, y2 + 30, 540, y2 + 30)
    box(545, y2, 190, 60, 'self-attention', 'fused kernel, 256 × 256', ORANGE, LORANGE)
    c.arrow(735, y2 + 30, 757, y2 + 30)
    box(760, y2, 150, 60, 'to image order', 'scatter; then proj', GREEN, LGREEN)

    # Dictionary attention: labels every pixel.
    y3 = 340
    c.line([(70, 260), (70, y3 + 30), (295, y3 + 30)])
    c.arrow(285, y3 + 30, 298, y3 + 30)
    box(300, y3, 210, 60, 'dictionary attention', 'cross-attention to 128 tokens', PURPLE, LPURPLE)
    c.arrow(405, y3 - 2, 405, y2 + 64, PURPLE, 3)
    c.text(415, (y3 + y2 + 60) / 2, 'each pixel\'s category', 13, True, PURPLE, anchor='lm')
    c.line([(510, y3 + 30), (925, y3 + 30)])
    c.text(715, y3 + 18, 'its own output', 12, color=MUTED)

    # The add.
    c.line([(910, y1 + 30), (925, y1 + 30), (925, y3 + 30)])
    c.line([(910, y2 + 30), (925, y2 + 30)])
    c.box(945, 205, 50, 50, GREY, outline=LINE, r=25)
    c.text(970, 230, '+', 22, True)
    c.arrow(925, 230, 943, 230)
    c.text(970, 275, 'input +', 12, color=MUTED)
    c.text(970, 291, '3 outputs', 12, color=MUTED)
    c.arrow(995, 230, 1040, 230)
    c.text(1062, 230, 'FFN', 13, color=MUTED)

    c.text(W / 2, 450, 'Window and category attention are the same kernel call; only the grouping differs: by location, or by content.', 14)
    c.text(W / 2, 476, 'Dictionary attention decides the content grouping, and adds its own output too.', 14, color=MUTED)
    c.save('atd-01-layer.png')

def atd_windows():
    """Regular and shifted windows, and the regions inside a wrapped window."""
    c = Chart(400)
    c.text(W / 2, 28, 'Window attention: regular in even layers, shifted by 8 pixels in odd layers', 20, True)
    S = 160                      # a 64 × 64-pixel image drawn 160 px wide: 4 × 4 windows of 40 px
    q = S / 8                    # half a window, 8 pixels

    def image(x0, y0):
        c.box(x0, y0, S, S, LBLUE, r=0)

    x1, y0 = 70, 90
    image(x1, y0)
    for i in range(5):
        c.line([(x1 + i * 40, y0), (x1 + i * 40, y0 + S)], BLUE, 2)
        c.line([(x1, y0 + i * 40), (x1 + S, y0 + i * 40)], BLUE, 2)
    c.text(x1 + S / 2, y0 + S + 26, 'even layers: 16 × 16 windows', 14, True)
    c.text(x1 + S / 2, y0 + S + 48, 'pixels on either side of a border never meet', 12, color=MUTED)

    x2 = 440
    image(x2, y0)
    c.box(x2, y0, S, q, LORANGE, r=0)              # top 8 rows: wrap to the bottom
    c.box(x2, y0, q, S, LGREEN, r=0)               # left 8 columns: wrap to the right
    c.box(x2, y0, q, q, LPURPLE, r=0)              # corner: wraps to the opposite corner
    for i in range(4):
        c.line([(x2 + q + i * 40, y0), (x2 + q + i * 40, y0 + S)], BLUE, 2)
        c.line([(x2, y0 + q + i * 40), (x2 + S, y0 + q + i * 40)], BLUE, 2)
    c.text(x2 + S / 2, y0 + S + 26, 'odd layers: grid moved by 8 pixels', 14, True)
    c.text(x2 + S / 2, y0 + S + 48, 'torch.roll wraps the cut strips around', 12, color=MUTED)

    x3 = 810
    w = 120
    c.box(x3, y0 + 20, w / 2, w / 2, LBLUE, r=0)
    c.box(x3 + w / 2, y0 + 20, w / 2, w / 2, LGREEN, r=0)
    c.box(x3, y0 + 20 + w / 2, w / 2, w / 2, LORANGE, r=0)
    c.box(x3 + w / 2, y0 + 20 + w / 2, w / 2, w / 2, LPURPLE, r=0)
    c.box(x3, y0 + 20, w, w, None, outline=BLUE, width=2, r=0)
    c.text(x3 + w / 2, y0 + 4, 'the bottom-right window', 13, True)
    c.text(x3 + w / 2, y0 + S + 26, '4 pieces from 4 image corners', 14, True)
    c.text(x3 + w / 2, y0 + S + 48, 'score −100 between pieces (the mask)', 12, color=MUTED)
    c.arrow(x2 + S + 20, y0 + S / 2, x3 - 20, y0 + S / 2)
    c.text(W / 2, 370, 'Windows along the right and bottom edge get the mask; all others see only real neighbours.', 14)
    c.save('atd-02-windows.png')


def atd_category():
    """Category attention: sort pixels by category, cut into groups, attend, put back."""
    c = Chart(400)
    c.text(W / 2, 28, 'Category attention: the same kernel on groups of similar pixels', 20, True)
    cats = [0, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0, 1, 0, 2, 1, 2]
    colr = [BLUE, ORANGE, GREEN]
    cell, x0 = 40, 230

    def row(y, seq, label, groups=False, labels=None):
        c.text(x0 - 20, y + cell / 2, label, 14, True, anchor='rm')
        for i, k in enumerate(seq):
            gx = (i // 4) * 16 if groups else 0
            c.box(x0 + i * (cell + 4) + gx, y, cell, cell, colr[k], r=4)
            if labels:
                c.text(x0 + i * (cell + 4) + gx + cell / 2, y + cell / 2, str(labels[i]), 12, True, WHITE)

    order = sorted(range(16), key=lambda i: cats[i])            # stable, like torch.sort(stable=True)
    row(70, cats, 'pixels, image order', labels=list(range(16)))
    c.text(x0 + 8 * (cell + 4), 128, 'category = the dictionary token each pixel matches best (one of 128)', 13, color=MUTED)
    row(160, [cats[i] for i in order], 'sorted by category', labels=order)
    row(250, [cats[i] for i in order], 'cut into groups', groups=True, labels=order)
    for g in range(4):
        gx = x0 + g * 4 * (cell + 4) + g * 16
        c.text(gx + 2 * (cell + 4) - 2, 312, f'group {g}', 13, color=MUTED)
    c.text(W / 2, 350, 'Here groups of 4; in ATD groups of 256, so 784 groups per 448 × 448 tile, each one "sequence" for the kernel.', 14)
    c.text(W / 2, 376, 'Afterwards each pixel\'s result is written back to its place in image order. No bias: the groups have no geometry.', 14,
           color=MUTED)
    c.save('atd-03-category.png')


def atd_steps():
    """The steps around the fused call today, and what one ATD kernel would replace."""
    c = Chart(400)
    c.text(W / 2, 28, 'Window attention in one shifted layer: the steps around the fused call', 20, True)
    steps = [('roll', GREY), ('cut into\nwindows', GREY), ('pad heads\n35 → 64', GREY), ('fused\nattention', BLUE),
             ('slice\n64 → 35', GREY), ('un-window', GREY), ('roll\nback', GREY)]
    bw, gap, x0, y = 120, 22, 40, 80
    for i, (t, col) in enumerate(steps):
        x = x0 + i * (bw + gap)
        c.box(x, y, bw, 64, col if col != GREY else GREY, outline=BLUE if col == BLUE else LINE)
        lines = t.split('\n')
        for j, ln in enumerate(lines):
            c.text(x + bw / 2, y + 32 + (j - (len(lines) - 1) / 2) * 20, ln, 14, col == BLUE, WHITE if col == BLUE else DARK)
        if i < len(steps) - 1:
            c.arrow(x + bw + 2, y + 32, x + bw + gap - 2, y + 32)
    bx = x0 + 3 * (bw + gap)
    c.box(bx - 30, y + 100, bw + 60, 50, LRED, outline=RED)
    c.text(bx + bw / 2, y + 125, 'build bias + mask', 13, True)
    c.arrow(bx + bw / 2, y + 98, bx + bw / 2, y + 68)
    c.text(W / 2, 270, 'Today: every grey step is a full pass over memory. Measured over a tile: 1,194 ms in all,', 15)
    c.text(W / 2, 296, '812 for padding and the fused call, 277 for rolls and windowing, 105 for the bias.', 15, color=MUTED)
    c.box(90, 322, 920, 50, LBLUE, outline=BLUE)
    c.text(550, 347, 'One ATD kernel: read rows from the image, compute the bias, pad to 40 on chip, write to the image', 14, True)
    c.save('atd-05-steps.png')


if __name__ == '__main__':
    two_matmuls()
    key_blocks()
    online_softmax()
    block_steps()
    row_reduce()
    atd_layer()
    atd_windows()
    atd_category()
    head_size()
    atd_steps()
