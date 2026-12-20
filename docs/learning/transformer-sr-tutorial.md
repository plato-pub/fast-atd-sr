# An introduction to transformer super-resolution

This tutorial explains how transformers upscale images, from the problem to a small working SwinIR-style model
(section 6). It assumes you know what a convolution and a matrix multiply are, but nothing about attention.

How ATD, the model this project accelerates, builds on this design is covered elsewhere: the model in
[atd-reading-notes.md](atd-reading-notes.md), its attention in [ATD on the Attention Kernel](gpu-attention-kernel-atd-tutorial.md), and its
data movement in [data-flow.md](atd-visual-dataflow.md).

## 1. The problem

Super-resolution (SR) turns a low-resolution (LR) image into a high-resolution (HR) one. At 4x, each input
pixel becomes 16 output pixels, so most of the output has to be inferred.

Many different HR images shrink to the same LR image, so there is no single correct answer. Bicubic
interpolation only computes a fixed weighted sum of nearby pixels, which looks blurry. A neural network instead learns, from many
LR/HR pairs, what plausible detail looks like.

![A macaw at 4x: input, bicubic, ATD and the original photo](../../samples/k23_compare.png)

Training choices decide what "plausible" means:

- **Pixel loss** (L1 or L2) rewards being close on average. It is faithful but tends towards smooth results.
- **Perceptual and GAN losses** reward looking realistic. They give sharper results but can invent detail.
- **Degradation** matters as much as the loss. A model trained only on cleanly shrunk images handles noise
  and JPEG artifacts badly. "Real-world" models train on blurred, noisy, compressed inputs.

Quality is often reported as PSNR, in dB, where higher means closer to the original pixel by pixel. PSNR does
not measure realism: a blurry image can outscore a sharp one whose texture is slightly wrong.

## 2. The shape of an SR network

Most modern SR networks, convolutional or transformer, share this outline:

```
LR image
  -> shallow features    one 3x3 conv: 3 channels -> C channels
  -> deep features       many blocks and a conv at LR resolution, plus a long skip connection
  -> upsampler           conv + PixelShuffle
  -> HR image
```

- **Nearly all the work happens at LR resolution.** This keeps cost down, as there are 16x fewer positions
  than at 4x output size.
- **The long skip connection** carries low-frequency content (overall shapes and colours) straight to the
  upsampler, so the deep layers can concentrate on the missing detail.
- **PixelShuffle** upsamples by rearranging: a tensor with `C*r*r` channels at H×W becomes C channels at
  `rH×rW`. Some models trained for real-world images use nearest-neighbour upsampling plus convs instead.

What differs between networks is mainly the deep-feature block. In SwinIR and HAT, a block is **several
transformer layers followed by one 3×3 convolution**, with a skip connection around the whole block. So
attention and convolution alternate, but per block rather than per layer. SwinIR has 6 blocks of 6 layers each.
The SwinIR authors add this convolution to bring in the built-in assumptions of convolution, such as treating
every position the same way. It also mixes neighbouring pixels across window borders.

The diagram shows this design, zooming in from the whole network to one attention step. Sections 4 and 5
explain panels 3 and 4, and section 6 implements all four. This is the basic SwinIR-style design: HAT
puts an extra attention branch inside each layer and adds one more attention layer before each block's convolution.

![Transformer SR architecture: the whole network, one transformer block, one transformer layer, and window attention](charts/transformer-sr-block-architecture.svg)

## 3. Why use attention?

A 3×3 convolution has two limits:

1. **It is local.** Distant pixels interact only after many layers.
2. **Its weights are fixed.** The same filter runs on sky, brick and hair.

Images are full of repetition: windows on a building, fence slats, strands of hair. A clear copy of a pattern
in one place can help restore a degraded copy elsewhere. Attention can exploit this, because it decides from
the content itself which pixels should share information.

## 4. Self-attention in one page

Treat each LR pixel's feature vector as a **token**. An H×W feature map becomes N = H·W tokens of C numbers.
Each token produces three vectors through learned linear layers:

- **Query (Q):** what am I looking for?
- **Key (K):** what do I contain?
- **Value (V):** what will I pass on if selected?

```
attention(Q, K, V) = softmax( Q K^T / sqrt(d) ) V
```

1. `Q K^T` scores every query against every key.
2. Dividing by `sqrt(d)`, where d is the length of each query and key, stops large scores from saturating the
   softmax, which would make training hard.
3. `softmax` turns each row of scores into weights that sum to 1.
4. Multiplying by V gives each token a weighted average of the others.

**Multi-head attention** splits the C channels into several groups and runs attention in each, so that
different heads can track different relationships.

Attention ignores position, so models add it back. SR models commonly use a **relative position bias**: a
learned number added to each score based on the offset between the two pixels.

A **transformer layer** wraps attention with a feed-forward network (FFN) that processes tokens individually:

```
x = x + Attention(LayerNorm(x))      # share information between tokens
x = x + FFN(LayerNorm(x))            # process each token
```

This order, with LayerNorm first, is what Swin, SwinIR and HAT use. The original 2017 transformer applied it
after each step instead.

## 5. The cost problem, and windows

Attention scores every pair of tokens, so its cost grows with N². Take a modest 256×256 input:

| | Scores per head | Memory per head (fp32) |
|---|---:|---:|
| Global attention (N = 65,536) | 4.3 billion | 16 GiB |
| 16×16 windows | 16.8 million | 64 MiB |

Global attention is impractical here. The [Swin Transformer](https://arxiv.org/abs/2103.14030) popularised
the standard fix: split the image into small windows and attend only within each one. Cost then grows
linearly with image size. SwinIR uses 8×8 windows; HAT uses 16×16.

Windows alone would never share information, so alternate layers **shift** the grid by half a window. Pixels
on either side of a border then land in the same window:

```
layer 1              layer 2 (shifted)
+----+----+          +--+----+--+
|    |    |          |  |    |  |
+----+----+          +--+----+--+
|    |    |          |  |    |  |
+----+----+          |  |    |  |
                     +--+----+--+
```

In practice the image is rolled cyclically so that every window stays full-size. A mask then stops pixels
from opposite edges of the image attending to each other.

## 6. A minimal working model

This is a toy SwinIR-style model. It is untrained, so its output is not meaningful, but every main piece is here, including
the shift mask and the relative position bias. It is written in the same style as this project's real model,
[`docs/learning/code/atd.py`](code/atd.py): the helper functions `partition`, `unpartition`, `attend` and `shift_mask` are
copied from it word for word, and the window-attention lines in `SwinLayer` are the same as in its `Layer`.

Two choices follow the real code rather than the textbook:

- **One image at a time, stored as tokens.** The feature map is kept as a table of shape `(pixels, channels)`, one row per
  pixel in raster order (left to right, then top to bottom). It is turned back into an image only for convolutions and windows.
- **Names match the checkpoint.** Attributes such as `attn_win.proj` look odd, but they are the names of the weights in the
  official checkpoint, so it loads without renaming. `Sub` exists only to create those names.

```python
# Shapes in the comments trace one 32x48 RGB image (H=32, W=48) through the toy defaults: dim=48, heads=4, scale=4.
# That is n = 32*48 = 1536 pixels, cut into (32/16) * (48/16) = 2*3 = 6 windows of 16*16 = 256 pixels.
# "e.g." marks a separate example, small enough to check by hand.
import torch                                                # tensors
import torch.nn as nn                                       # layers with learned weights
import torch.nn.functional as F                             # functions without weights, e.g. gelu

WS = 16                                                     # window side: a window holds 16*16 = 256 pixels


def partition(x, H, W):                                     # (H, W, k) image -> (windows, 256, k)
    # e.g. 4x4 pixels numbered 0-15 with WS=2 -> windows [0 1 4 5] [2 3 6 7] [8 9 12 13] [10 11 14 15]
    # (32, 48, k) -view-> (2, 16, 3, 16, k) -transpose-> (2, 3, 16, 16, k) -reshape-> (6, 256, k)
    return x.view(H // WS, WS, W // WS, WS, -1).transpose(1, 2).reshape(-1, WS * WS, x.shape[-1])


def unpartition(x, H, W):                                   # (windows, 256, k) -> (H, W, k): partition in reverse
    # (6, 256, k) -view-> (2, 3, 16, 16, k) -transpose-> (2, 16, 3, 16, k) -reshape-> (32, 48, k)
    return x.view(H // WS, W // WS, WS, WS, -1).transpose(1, 2).reshape(H, W, -1)


def attend(qkv, heads, scale, bias=None):                   # attention within each group: (g, 256, 3C) -> (g, 256, C)
    g, n, c3 = qkv.shape                                    # 6 groups, 256 pixels, 3*48 = 144 channels
    # Split Q/K/V and heads: (6, 256, 144) -view-> (6, 256, 3, 4, 12) -permute-> 3 x (6, 4, 256, 12)
    q, k, v = qkv.view(g, n, 3, heads, c3 // 3 // heads).permute(2, 0, 3, 1, 4)
    # Score each pixel against each other pixel in its group: (6, 4, 256, 12) @ (6, 4, 12, 256) -> (6, 4, 256, 256)
    a = (q * scale) @ k.transpose(-2, -1)                   # scale = 1/sqrt(12) here, so scores stay moderate
    if bias is not None:                                    # window attention passes the position bias
        a += bias                                           # (4, 256, 256), or (6, 4, 256, 256) with the shift mask
    # softmax: each row of 256 scores -> weights summing to 1, e.g. [2 0] -> [.88 .12]
    # @ v: (6, 4, 256, 256) @ (6, 4, 256, 12) -> (6, 4, 256, 12), a weighted average, e.g. .88*v0 + .12*v1
    # transpose + reshape rejoins the heads: (6, 256, 4, 12) -> (6, 256, 48)
    return (a.softmax(-1) @ v).transpose(1, 2).reshape(g, n, c3 // 3)


def shift_mask(H, W, s):                                    # keeps apart pixels that meet only by wrapping around
    # Label each row (or column): 0 = untouched, 1 = in the last window, 2 = wrapped in from the other edge
    # e.g. L=6 with WS=4, s=2: [0 0 1 1 2 2]
    r = lambda L: (torch.arange(L) >= L - WS).long() + (torch.arange(L) >= L - s).long()
    # Region of each pixel = row label * 3 + column label (0-8), cut into windows like the image: (6, 256)
    m = partition((r(H)[:, None] * 3 + r(W)[None])[..., None].float(), H, W)[..., 0]
    # -100 where two pixels of a window are in different regions, else 0. Softmax then gives them about
    # exp(-100) = 4e-44 of the weight. (6, 1, 256) vs (6, 256, 1) -> (6, 256, 256), plus a heads axis: (6, 1, 256, 256)
    return ((m[:, None, :] != m[:, :, None]) * -100.0)[:, None]


class Sub(nn.Module):                                       # an empty container that only supplies names
    def __init__(self, **kw):                               # e.g. Sub(proj=nn.Linear(48, 48))
        super().__init__()                                  # required before adding sub-layers
        for k, v in kw.items():                             # each keyword becomes an attribute ...
            setattr(self, k, v)                             # ... so its weight is called e.g. "attn_win.proj.weight"


class SwinLayer(nn.Module):                                 # one SwinIR-style layer: window attention, then an FFN
    def __init__(self, dim, heads, shift):                  # 48, 4, and 0 or 8
        super().__init__()                                  # required before adding sub-layers
        self.heads, self.shift = heads, shift               # plain settings, not learned
        # Rescale each pixel to mean 0, variance 1, e.g. [1 3] -> [-1 1]; then a learned scale and offset
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.wqkv = nn.Linear(dim, 3 * dim)                 # 48 -> 144: Q, K and V from one matrix multiply
        self.attn_win = Sub(proj=nn.Linear(dim, dim))       # 48 -> 48: mixes the heads' results
        # One learned number per head for each possible offset between two pixels of a window: 31*31 = 961
        self.attn_win.relative_position_bias_table = nn.Parameter(torch.zeros((2 * WS - 1) ** 2, heads))
        # The FFN: 48 -> 96 -> 48, applied to each pixel separately
        self.fc1, self.fc2 = nn.Linear(dim, 2 * dim), nn.Linear(2 * dim, dim)

    def forward(self, x, H, W, rpi, mask):                  # x: (1536, 48), one row per pixel
        n, C = x.shape                                      # 1536, 48
        qkv = self.wqkv(self.norm1(x))                      # (1536, 144)
        s = self.shift                                      # 0 or 8
        img = qkv.view(H, W, 3 * C)                         # rows in raster order are already an image: (32, 48, 144)
        if s:                                               # odd layers only
            # Shift the grid by moving the pixels, e.g. s=1: [0 1 2 3] -> [1 2 3 0]
            # Windows of 2 were [0 1] [2 3], now [1 2] [3 0]: 1 and 2 finally meet, and the mask keeps 3 and 0 apart
            img = torch.roll(img, (-s, -s), (0, 1))
        # Look up the bias of every pixel pair: 65,536 table rows -> (256, 256, 4) -> (4, 256, 256), one map per head
        bias = self.attn_win.relative_position_bias_table[rpi].view(WS * WS, WS * WS, -1).permute(2, 0, 1)
        bias = bias + mask if s else bias                   # shifted: (6, 4, 256, 256), as some windows need the mask
        y = attend(partition(img, H, W), self.heads, (C // self.heads) ** -0.5, bias)  # (6, 256, 48)
        y = unpartition(self.attn_win.proj(y), H, W)        # (6, 256, 48) -> (32, 48, 48)
        if s:                                               # undo the shift: [1 2 3 0] -> [0 1 2 3]
            y = torch.roll(y, (s, s), (0, 1))
        x = x + y.view(n, C)                                # "x +" is a skip: attention adds a correction
        # Same pattern for the FFN. GELU is a smooth ReLU, e.g. [-2 2] -> [-.05 1.95]; without it two Linears act as one
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class SwinBlock(nn.Module):                                 # several layers, then one conv
    def __init__(self, dim, depth, heads):                  # 48, 2, 4
        super().__init__()                                  # required before adding sub-layers
        # Even layers use the plain grid, odd ones shift by half a window: 0, 8, 0, 8, ...
        self.layers = nn.ModuleList(SwinLayer(dim, heads, 0 if i % 2 == 0 else WS // 2) for i in range(depth))
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)            # 3x3, stride 1, padding 1 keeps H, W; mixes across window borders

    def forward(self, x, H, W, rpi, mask):                  # x: (1536, 48)
        r = x                                               # keep the input for the skip around the block
        for layer in self.layers:                           # in order
            x = layer(x, H, W, rpi, mask)                   # (1536, 48) in and out
        # A conv needs (1, channels, H, W): (1536, 48) -t-> (48, 1536) -reshape-> (1, 48, 32, 48), and back after
        return self.conv(x.t().reshape(1, -1, H, W)).view(x.shape[1], -1).t().contiguous() + r


class TinySR(nn.Module):                                    # (1, 3, 32, 48) -> (1, 3, 128, 192)
    def __init__(self, dim=48, blocks=2, depth=2, heads=4, scale=4):  # SwinIR: dim 180, 6 blocks of 6 layers, 6 heads
        super().__init__()                                  # required before adding sub-layers
        # Row and column of each pixel in a window: (2, 256), e.g. WS=2: rows [0 0 1 1], columns [0 1 0 1]
        c = torch.stack(torch.meshgrid(torch.arange(WS), torch.arange(WS), indexing='ij')).flatten(1)
        d = (c[:, :, None] - c[:, None, :]) + WS - 1        # offset of every pair, shifted to 0-30: (2, 256, 256)
        # Offset -> one table row, (256, 256). e.g. WS=2: a pixel with itself -> row 4; pixel 0 with pixel 3 -> row 0
        self.register_buffer('relative_position_index_SA', d[0] * (2 * WS - 1) + d[1])
        self.conv_first = nn.Conv2d(3, dim, 3, 1, 1)        # shallow features: RGB -> 48 numbers per pixel
        self.layers = nn.ModuleList(SwinBlock(dim, depth, heads) for _ in range(blocks))  # 2 blocks of 2 layers
        self.conv_after_body = nn.Conv2d(dim, dim, 3, 1, 1)  # last conv before the long skip
        # 48 -> 3*4*4 channels, then each pixel's channels become 4x4 RGB pixels
        # e.g. scale 2, one channel per colour: a pixel with channels [a b c d] -> 2x2 pixels [[a b] [c d]]
        self.upsample = nn.Sequential(nn.Conv2d(dim, 3 * scale**2, 3, 1, 1), nn.PixelShuffle(scale))

    def forward(self, x):                                   # x: (1, 3, 32, 48); H and W must be multiples of 16
        H, W = x.shape[-2:]                                 # 32, 48
        f0 = self.conv_first(x)                             # (1, 48, 32, 48)
        t = f0.flatten(2)[0].t().contiguous()               # to tokens: (1, 48, 1536) -> (48, 1536) -> (1536, 48)
        rpi = self.relative_position_index_SA.view(-1)      # (65536,): table row of each pixel pair
        mask = shift_mask(H, W, WS // 2)                    # (6, 1, 256, 256), made once, used by every shifted layer
        for block in self.layers:                           # nearly all the compute is here
            t = block(t, H, W, rpi, mask)                   # (1536, 48)
        y = self.conv_after_body(t.t().reshape(1, -1, H, W)) + f0  # back to an image, plus the long skip: (1, 48, 32, 48)
        return self.upsample(y)                             # (1, 3, 128, 192)
```

With the same weights, `SwinLayer` gives the same output as the official SwinIR layer with 16×16 windows, including the
windows that wrap around the edge: in a test with random weights, the outputs were identical in fp32.

Real models also pad the input to a multiple of the window size, subtract a mean colour, and have far more layers and
channels.

## 7. Glossary

| Term | Meaning |
|---|---|
| Token | One feature vector; in these SR models, one LR pixel |
| Head | One of several parallel attention computations |
| Window | A fixed square of pixels that attend to each other |
| Cross-attention | Attention where keys and values come from a different source than the queries |
| MSA | Multi-head self-attention |
| FFN | Feed-forward network, applied to each token separately |
| Depthwise convolution | A convolution that filters each channel on its own |
| SDPA | Scaled dot-product attention, and PyTorch's built-in function for it |
| PSNR | Pixel-level similarity to a reference, in dB |

## 8. Further reading

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762): the original transformer.
2. [Swin Transformer](https://arxiv.org/abs/2103.14030): shifted windows.
3. [SwinIR](https://arxiv.org/abs/2108.10257): the clearest starting point for transformer SR.
4. [PixelShuffle](https://arxiv.org/abs/1609.05158): efficient upsampling.
5. [Real-ESRGAN](https://arxiv.org/abs/2107.10833): training for real-world degradation.
6. [The Perception-Distortion Tradeoff](https://arxiv.org/abs/1711.06077): why PSNR and realism conflict.
