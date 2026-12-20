"""ATD v1 (CVPR 2024): the Adaptive Token Dictionary super-resolution model, for inference only.

This is the compact, line-by-line annotated version of the model that the learning documents explain. It computes the same
as the official code (src/official/atd_arch.py). The optimised model the project builds and measures is src/fast.
Derived from the official ATD code, Apache License 2.0 (LICENSES/Apache-2.0-ATD.txt; see NOTICE).

This file builds the model that the 4xNomosWebPhoto_atd checkpoint was trained with, and computes the same result as
the official code (github.com/LabShuHangGU/Adaptive-Token-Dictionary, commit d25fd84). Every weight keeps the name it
has in the checkpoint, so the checkpoint loads without any renaming.

It differs from the official code in four ways, none of which change the result:
  - it processes one image at a time;
  - it sorts pixels with a stable sort, so pixels with the same category always stay in reading order;
  - it keeps the features as a table with one row per pixel, which avoids copying data between layouts;
  - it can run in half precision (16-bit numbers), keeping three steps in full precision where 16 bits overflow.

The default settings are those of the four-times model: 210 channels, 6 blocks of 6 layers, 6 attention heads,
16 by 16 pixel windows, a dictionary of 128 tokens per block, and category groups of 256 pixels.

How to read the comments
------------------------
The comments follow one real run: a photo 40 pixels high and 60 pixels wide, enlarged four times to 160 by 240.
  - The model first pads the photo to 48 by 64 pixels, because window attention needs both sides to be multiples
    of 16. It then works on 48 times 64 = 3,072 pixels.
  - Each pixel is described by 210 numbers, called channels. Attention splits them into 6 heads of 35 channels.
  - Window attention cuts the image into 3 rows of 4 windows, 12 windows in all, each 16 by 16 = 256 pixels.
  - Category attention sorts the pixels by content and cuts the sorted list into 3,072 / 256 = 12 groups.
  - Each block has a dictionary of 128 learned tokens. Pixels are compared with them using 20 numbers each.
The features are kept as a table with one row per pixel and one column per channel. The rows are in reading order:
left to right along the top row of the image, then the next row, and so on. So row i is the pixel in image row
i // W and image column i % W.

"Shape" gives the size of a tensor along each of its dimensions, and says what each dimension counts.
"For example" introduces a separate example that is small enough to check by hand.

Background: docs/learning/transformer-sr-tutorial.md (transformer SR, with a toy model built from the same helpers)
and docs/learning/gpu-attention-kernel-atd-tutorial.md (ATD's three attentions).
"""
# The math module gives plain-number functions; this file uses the natural logarithm and the base-2 logarithm.
import math
# PyTorch holds the numbers in tensors and runs the calculations on the processor or on a graphics card.
import torch
# The nn module provides layers that hold learned weights, such as linear layers and convolutions.
import torch.nn as nn
# The functional module provides the same kinds of operations without weights, such as the GELU activation.
import torch.nn.functional as F

# The side of an attention window, in pixels. A window holds 16 times 16 = 256 pixels, and category attention uses
# groups of the same size.
WS = 16


def partition(x, H, W):
    """Cut an image into windows of 16 by 16 pixels, and list each window's 256 pixels in reading order."""
    # Picture: docs/learning/charts/flow-04-partition.png
    # The input has shape 48 rows by 64 columns by k channels; the result has shape 12 windows by 256 pixels by
    # k channels. The view splits each side into windows and positions within a window (3 by 16 rows, 4 by 16
    # columns); the transpose brings the two window numbers together; the reshape joins each window's 16 by 16
    # pixels into one list of 256.
    # For example, a 4 by 4 image with pixels numbered 0 to 15 and windows of 2 by 2 gives four windows: pixels
    # 0, 1, 4 and 5; then 2, 3, 6 and 7; then 8, 9, 12 and 13; and finally 10, 11, 14 and 15.
    return x.view(H // WS, WS, W // WS, WS, -1).transpose(1, 2).reshape(-1, WS * WS, x.shape[-1])


def unpartition(x, H, W):
    # Picture: docs/learning/charts/flow-04-partition.png
    # Undo partition: put the windows back together into one image. The input has shape 12 windows by 256
    # pixels by 210 channels, and the result has shape 48 rows by 64 columns by 210 channels.
    return x.view(H // WS, W // WS, WS, WS, -1).transpose(1, 2).reshape(H, W, -1)


def attend(qkv, heads, scale, bias=None):
    """Multi-head attention inside each group of 256 pixels: each pixel takes a weighted average of its group."""
    # The input holds each pixel's query, key and value side by side. Its shape is 12 groups by 256 pixels by
    # 630 numbers, which is 3 times 210 channels. Groups are windows for window attention, and category groups
    # for category attention.
    g, n, c3 = qkv.shape
    # Separate the query, key and value, and split each into 6 heads of 35 channels. Each of q, k and v then has
    # shape 12 groups by 6 heads by 256 pixels by 35 channels.
    q, k, v = qkv.view(g, n, 3, heads, c3 // 3 // heads).permute(2, 0, 3, 1, 4)
    # Score every pixel's query against every key in its group. The result has shape 12 groups by 6 heads by
    # 256 by 256 scores. Scaling first keeps the scores in a useful range: window attention uses 1 divided by the
    # square root of 35, which is 0.169; category attention uses a learned value of at most 100.
    a = (q * scale) @ k.transpose(-2, -1)
    # Window attention also adds a bias that depends on where the two pixels sit in the window, plus the mask in
    # shifted layers. Category attention passes no bias. Adding in place saves memory.
    if bias is not None:
        a += bias
    # Softmax turns each row of 256 scores into weights between 0 and 1 that add up to 1. For example, scores of
    # 2 and 0 become weights of 0.88 and 0.12. Multiplying by the values then gives each pixel a weighted average
    # of the values in its group, such as 0.88 of the first value plus 0.12 of the second. Finally the 6 heads
    # are put side by side again, which gives shape 12 groups by 256 pixels by 210 channels.
    return (a.softmax(-1) @ v).transpose(1, 2).reshape(g, n, c3 // 3)


def shift_mask(H, W, s):
    """Build the mask that stops pixels from opposite edges of the image attending to each other."""
    # Picture: docs/learning/charts/flow-05-shift-and-mask.png
    # Shifted layers roll the image up and to the left before cutting it into windows. The windows along the
    # bottom and the right edge then contain pixels that were far apart in the original image. This mask holds
    # -100 for every pair of such pixels and 0 for every other pair.
    # The function below labels each row (or column) of the rolled image: 0 if it is not in the last window,
    # 1 if it is in the last window and was there before rolling, and 2 if it was rolled in from the other edge.
    # For example, 6 rows with windows of 4 and a shift of 2 are labelled 0, 0, 1, 1, 2, 2. In the real run,
    # with 48 rows and a shift of 8, rows 0 to 31 get 0, rows 32 to 39 get 1, and rows 40 to 47 get 2.
    r = lambda L: (torch.arange(L) >= L - WS).long() + (torch.arange(L) >= L - s).long()
    # Combine the row and column labels into a region number from 0 to 8 for every pixel, then cut the image of
    # region numbers into windows, like the image itself. The result has shape 12 windows by 256 pixels.
    m = partition((r(H)[:, None] * 3 + r(W)[None])[..., None].float(), H, W)[..., 0]
    # Compare the regions of every pair of pixels in each window, giving shape 12 windows by 256 by 256. Pairs in
    # different regions get -100, so that after softmax they receive almost no weight (about 4 times 10 to the
    # power -44). The extra dimension of size 1 lets all 6 heads share the same mask. Only the windows on the
    # bottom row or the right-hand column, 6 of the 12 here, contain any -100.
    return ((m[:, None, :] != m[:, :, None]) * -100.0)[:, None]


class Sub(nn.Module):
    """An empty container that only gives its contents the names they have in the checkpoint."""
    # The official code nests its layers inside other classes, and the weights in the checkpoint are named after
    # that nesting. For example, storing Sub(proj=...) as self.attn_win makes the weight's name
    # "attn_win.proj.weight", as the checkpoint expects.
    def __init__(self, **kw):
        # Every PyTorch layer must call this before it can hold sub-layers.
        super().__init__()
        # Store each keyword argument as a named sub-layer or parameter of this container.
        for k, v in kw.items():
            setattr(self, k, v)


class Layer(nn.Module):
    """One ATD layer: three kinds of attention added together, a feed-forward network, and a dictionary update."""
    def __init__(self, dim, heads, tokens, rdim, shift, last):
        # The arguments for this model are 210 channels, 6 heads, 128 dictionary tokens, 20 numbers for comparing
        # pixels with tokens, a shift of 0 or 8 pixels, and whether this is the last of its block's 6 layers.
        super().__init__()
        # Keep the plain settings; they are not learned.
        self.heads, self.shift, self.last = heads, shift, last
        # Layer normalisation rescales each pixel's 210 numbers to an average of 0 and a spread of 1, then applies
        # a learned scale and offset to each channel. For example, the numbers 1 and 3 become -1 and 1.
        # The first one is used before attention, the second before the feed-forward network.
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        # One linear layer computes every pixel's query, key and value at once, turning 210 numbers into 630.
        # Window attention and category attention both use them.
        self.wqkv = nn.Linear(dim, 3 * dim)
        # Token dictionary attention: the pixels' queries and the dictionary's keys are reduced to 20 numbers for
        # comparing; the dictionary's values keep all 210 channels.
        self.attn_atd = Sub(wq=nn.Linear(dim, rdim), wk=nn.Linear(dim, rdim), wv=nn.Linear(dim, dim))
        # One learned number per dictionary token, 128 in all, which sets how sharply that token selects pixels.
        self.attn_atd.scale = nn.Parameter(torch.zeros(tokens))
        # Category attention: a linear layer that mixes the heads' results, from 210 channels to 210.
        self.attn_aca = Sub(proj=nn.Linear(dim, dim))
        # Category attention: the learned scale for its scores, stored as a logarithm.
        self.attn_aca.logit_scale = nn.Parameter(torch.zeros(1, 1))
        # Window attention: a linear layer that mixes the heads' results, from 210 channels to 210.
        self.attn_win = Sub(proj=nn.Linear(dim, dim))
        # Window attention: one learned number per head for every possible offset between two pixels of a window.
        # Offsets run from 15 up to 15 down and from 15 left to 15 right, so there are 31 times 31 = 961 rows,
        # each with one number for each of the 6 heads.
        self.attn_win.relative_position_bias_table = nn.Parameter(torch.zeros((2 * WS - 1) ** 2, heads))
        # The feed-forward network works with 420 hidden channels, twice the 210 of the layer.
        hid = 2 * dim
        # The feed-forward network: a linear layer from 210 to 420 channels; then a 5 by 5 convolution that filters
        # each of the 420 channels on its own (a depthwise convolution, padded so the image stays 48 by 64),
        # followed by the GELU activation; and a linear layer from 420 back to 210.
        self.convffn = Sub(fc1=nn.Linear(dim, hid), fc2=nn.Linear(hid, dim),
                           dwconv=Sub(depthwise_conv=nn.Sequential(nn.Conv2d(hid, hid, 5, 1, 2, groups=hid), nn.GELU())))
        # Only the first five layers of a block update the dictionary, because the last has no next layer to pass it to.
        if not last:
            # Instance normalisation rescales each token's 3,072 similarity scores, one per pixel, to an average of 0
            # and a spread of 1, then applies a learned scale and offset for each token.
            self.norm3 = nn.InstanceNorm1d(tokens, affine=True)
            # One learned number per token, 128 in all, which sets how much of its old value the token keeps.
            self.sigma = nn.Parameter(torch.zeros(tokens, 1))

    def forward(self, x, td, H, W, rpi, mask):
        # x holds the pixel features, with shape 3,072 pixels by 210 channels. td is the dictionary, with shape
        # 128 tokens by 210 channels.
        n, C = x.shape
        # Normalise each pixel's features. The shape stays 3,072 pixels by 210 channels.
        h = self.norm1(x)
        # Each pixel's query, key and value, side by side: 3,072 pixels by 630 numbers.
        qkv = self.wqkv(h)

        # First branch, token dictionary cross-attention (TDCA): every pixel looks up the block's dictionary.
        # A short name for this branch's weights.
        a = self.attn_atd
        # Reduce the pixels and the tokens to 20 numbers each, then scale every such list of 20 to a length of 1.
        # For example, the pair of numbers 3 and 4 has length 5 and becomes 0.6 and 0.8. The results have shapes
        # 3,072 pixels by 20 and 128 tokens by 20.
        q, k = F.normalize(a.wq(h), dim=-1), F.normalize(a.wk(td), dim=-1)
        # Picture: docs/learning/charts/flow-06-dictionary-similarity.png
        # Multiplying them gives the similarity of every pixel to every token, between -1 and 1, with shape 3,072
        # pixels by 128 tokens. Each token's similarities are then multiplied by between 1 and 5.85 (that is,
        # 1 plus its learned scale times the logarithm of 128), and softmax turns each pixel's 128 scores into
        # weights that add up to 1. For example, similarities of 0.9 and 0.1 multiplied by 5 become weights of
        # 0.98 and 0.02.
        sim = ((q @ k.t()) * (1 + a.scale.clamp(0, 1) * math.log(td.shape[0]))).softmax(-1)
        # Each pixel's weighted mix of the tokens' values: 3,072 by 128 weights times 128 by 210 values gives
        # 3,072 pixels by 210 channels.
        x_td = sim @ a.wv(td)

        # Second branch, category attention (AC-MSA): pixels are sorted by the token they match best, and attention
        # runs within groups of 256 similar pixels, wherever they are in the image.
        # Picture: docs/learning/charts/flow-07-categories.png
        # Each pixel's category is the token it is most similar to. Sorting the categories gives the pixel numbers
        # in category order. For example, four pixels in categories 7, 2, 7 and 0 are put in the order 3, 1, 0, 2.
        # The sort is stable, so pixels in the same category keep their reading order: pixel 0 comes before
        # pixel 2. The result lists all 3,072 pixel numbers.
        idx = torch.sort(sim.argmax(-1), dim=-1, stable=True)[1]
        # The scale for the scores: e raised to the learned logarithm, capped at 100.
        scale = self.attn_aca.logit_scale.clamp(max=math.log(100)).exp()
        # Fetch the pixels' queries, keys and values in category order, cut the sorted list into 12 groups of 256
        # pixels, run attention inside each group, and lay the results out again as one row per sorted pixel:
        # 3,072 pixels by 210 channels.
        y = attend(qkv.index_select(0, idx).view(-1, WS * WS, 3 * C), self.heads, scale).view(n, C)
        # Put every row back at its own pixel: row i of the result belongs to pixel number idx[i]. For example,
        # with the order 3, 1, 0, 2 and result rows a, b, c and d, pixels 0 to 3 receive c, b, d and a.
        # Then mix the heads' results with the linear layer. The shape stays 3,072 pixels by 210 channels.
        x_ac = self.attn_aca.proj(torch.empty_like(y).index_copy_(0, idx, y))

        # Third branch, shifted-window attention (SW-MSA): attention within 16 by 16 windows, with a learned bias that
        # depends on where the two pixels sit in the window.
        # The shift is 0 on the first, third and fifth layers of a block, and 8 pixels (half a window) on the others.
        s = self.shift
        # Because the rows are in reading order, the table can be read as an image: 48 rows by 64 columns by 630.
        img = qkv.view(H, W, 3 * C)
        # Picture: docs/learning/charts/flow-05-shift-and-mask.png
        # On shifted layers, move the image up and to the left by 8 pixels, so that the window borders fall halfway
        # between the previous ones. For example, rolling the pixels 0, 1, 2, 3 by one gives 1, 2, 3, 0: windows of
        # two pixels were (0, 1) and (2, 3), and become (1, 2) and (3, 0), so pixels 1 and 2 now meet. The mask
        # keeps pixels 3 and 0 apart, because they only meet by wrapping around the edge.
        if s:
            img = torch.roll(img, (-s, -s), (0, 1))
        # Picture: docs/learning/charts/flow-08-position-bias.png
        # Look up the learned bias for every pair of pixels in a window: 65,536 pairs, each with one number per
        # head. The result has shape 6 heads by 256 by 256.
        bias = self.attn_win.relative_position_bias_table[rpi].view(WS * WS, WS * WS, -1).permute(2, 0, 1)
        # On shifted layers, add the mask, which gives every window its own copy: 12 windows by 6 heads by 256 by 256.
        bias = bias + mask if s else bias
        # Cut the image into 12 windows of 256 pixels and run attention inside each, scaling the scores by 1
        # divided by the square root of 35. The result has shape 12 windows by 256 pixels by 210 channels.
        y = attend(partition(img, H, W), self.heads, (C // self.heads) ** -0.5, bias)
        # Mix the heads' results with the linear layer, then put the windows back together: 48 by 64 by 210.
        y = unpartition(self.attn_win.proj(y), H, W)
        # On shifted layers, move the image back down and to the right by 8 pixels, to undo the shift.
        if s:
            y = torch.roll(y, (s, s), (0, 1))

        # Add all three kinds of attention to the layer's input, which keeps the input as a skip connection.
        # The shape stays 3,072 pixels by 210 channels.
        x = x + y.view(n, C) + x_td + x_ac

        # The feed-forward network with its convolution (ConvFFN). It is computed with channels first, because the
        # matrix multiplications can produce and read that layout directly, so no data needs to be rearranged.
        # A short name for the feed-forward network's weights.
        f = self.convffn
        # The first linear layer, computed as weights times the transposed input plus the bias: 420 by 210 weights
        # times 210 by 3,072 inputs gives 420 channels by 3,072 pixels. This channels-first layout is what the
        # convolution needs. GELU is a smooth version of ReLU: for example, -2 becomes -0.05 and 2 becomes 1.95.
        h = F.gelu(torch.addmm(f.fc1.bias[:, None], f.fc1.weight, self.norm2(x).t()))
        # Picture: docs/learning/charts/flow-09-ffn-channels.png
        # The 420 by 3,072 table is already laid out in memory as an image of 420 channels, 48 by 64 pixels. Run the
        # depthwise convolution and GELU on it, and add the result to its input. The shape stays 420 by 3,072.
        h = h + f.dwconv.depthwise_conv(h.view(1, -1, H, W)).view(-1, n)
        # The second linear layer reads the table transposed, without copying it: 3,072 by 420 inputs times 420 by
        # 210 weights, plus the bias, gives 3,072 pixels by 210 channels. Adding it to x is another skip connection.
        x = x + torch.addmm(f.fc2.bias, h.t(), f.fc2.weight.t())

        # Adaptive dictionary refinement (ADR): update the dictionary for the next layer, using this image.
        # Only the first five layers of a block update the dictionary.
        if not self.last:
            # The share of its old value that each token keeps, between 0 and 1. For example, a learned value of 0
            # gives a share of 0.5. Shape: 128 tokens by 1.
            g = torch.sigmoid(self.sigma)
            # Transposing the similarities gives each token's similarity to all 3,072 pixels, with shape 128 tokens
            # by 3,072 pixels. Each token's row is normalised (instance normalisation needs an extra leading
            # dimension, which is added and then removed), and softmax over the pixels turns it into weights that
            # pick out the pixels this token matches. Multiplying by the pixel features gives each token the
            # weighted average of those pixels: 128 tokens by 210 channels. Each token then keeps its share of the
            # old value and takes the rest from this summary of the image.
            td = g * td + (1 - g) * (self.norm3(sim.t()[None])[0].softmax(-1) @ x)
        # Return the new pixel features and the dictionary for the next layer.
        return x, td


class Block(nn.Module):
    """One ATD block: 6 layers sharing one dictionary, a convolution, and a skip connection around the whole block."""
    def __init__(self, dim, depth, heads, tokens, rdim):
        # The arguments for this model are 210 channels, 6 layers, 6 heads, 128 tokens and 20 comparison numbers.
        super().__init__()
        # Six layers. Every second layer, starting with the second, is shifted by half a window (8 pixels).
        # The sixth layer is marked as the last, so it does not update the dictionary.
        self.residual_group = Sub(layers=nn.ModuleList(
            Layer(dim, heads, tokens, rdim, 0 if i % 2 == 0 else WS // 2, i == depth - 1) for i in range(depth)))
        # This block's learned dictionary: 128 tokens of 210 channels.
        self.residual_group.td = nn.Parameter(torch.zeros(tokens, dim))
        # A 3 by 3 convolution, padded so that the image stays 48 by 64. It mixes neighbouring pixels across
        # window borders.
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x, H, W, rpi, mask):
        # Keep the block's input for the skip connection. The first layer starts from the learned dictionary.
        r, td = x, self.residual_group.td
        # Run the six layers in order. Each one returns new pixel features (3,072 by 210) and the dictionary
        # updated for the next layer (128 by 210).
        for layer in self.residual_group.layers:
            x, td = layer(x, td, H, W, rpi, mask)
        # The convolution's precision: 16-bit after half(), except in the last block, which stays 32-bit.
        dt = self.conv.weight.dtype
        # Convert the features and the skip connection to that precision.
        x, r = x.to(dt), r.to(dt)
        # The convolution needs an image: transpose the table to 210 channels by 3,072 pixels and read it as an
        # image of 48 by 64. After the convolution, turn it back into a table of 3,072 pixels by 210 channels,
        # stored row by row so that later steps can read it quickly, and add the block's input.
        return self.conv(x.t().reshape(1, -1, H, W)).view(x.shape[1], -1).t().contiguous() + r


class ATD(nn.Module):
    """The whole network: an RGB image of 40 by 60 pixels in, an RGB image of 160 by 240 pixels out."""
    def __init__(self, dim=210, blocks=6, depth=6, heads=6, tokens=128, rdim=20, feat=64, scale=4):
        # The defaults are the settings of the four-times model in the checkpoint.
        super().__init__()
        # The output is 4 times larger than the input in each direction.
        self.scale = scale
        # The average colour (red, green, blue), subtracted from the input and added back at the end. It is not in
        # the checkpoint, which is why it is marked as not persistent.
        self.register_buffer('mean', torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1), persistent=False)
        # The row and the column of each of the 256 pixels in a window, giving shape 2 by 256. For example, in a
        # 2 by 2 window the rows are 0, 0, 1, 1 and the columns are 0, 1, 0, 1.
        c = torch.stack(torch.meshgrid(torch.arange(WS), torch.arange(WS), indexing='ij')).flatten(1)
        # The vertical and horizontal offset between every pair of pixels, from -15 to 15, plus 15 so that they
        # run from 0 to 30. Shape: 2 by 256 by 256.
        d = (c[:, :, None] - c[:, None, :]) + WS - 1
        # Turn each pair's two offsets into one row number of the bias table, from 0 to 960. For example, in a
        # 2 by 2 window (a table of 9 rows), any pixel paired with itself uses row 4, and the top-left pixel paired
        # with the bottom-right one uses row 0. This table of row numbers is stored in the checkpoint under this name.
        self.register_buffer('relative_position_index_SA', d[0] * (2 * WS - 1) + d[1])
        # The first convolution turns each pixel's 3 colours into 210 channels.
        self.conv_first = nn.Conv2d(3, dim, 3, 1, 1)
        # A layer normalisation applied to the features before the first block.
        self.patch_embed = Sub(norm=nn.LayerNorm(dim))
        # The six blocks, each of six layers, which do nearly all of the work.
        self.layers = nn.ModuleList(Block(dim, depth, heads, tokens, rdim) for _ in range(blocks))
        # A layer normalisation applied after the last block.
        self.norm = nn.LayerNorm(dim)
        # A 3 by 3 convolution after the blocks, before the long skip connection.
        self.conv_after_body = nn.Conv2d(dim, dim, 3, 1, 1)
        # A convolution that reduces the 210 channels to 64 before enlarging, followed by LeakyReLU, which keeps
        # positive numbers and multiplies negative ones by 0.01. For example, -2 becomes -0.02 and 2 stays 2.
        self.conv_before_upsample = nn.Sequential(nn.Conv2d(dim, feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
        # Enlarging four times is done by doubling the size twice. This list collects the layers that do it.
        up = []
        # The base-2 logarithm of 4 is 2, so this runs twice.
        for _ in range(int(math.log2(scale))):
            # A convolution turns 64 channels into 256, then pixel shuffle rearranges each pixel's 256 channels into
            # a 2 by 2 square of pixels with 64 channels each. For example, with one channel per new pixel, a pixel
            # with channels a, b, c and d becomes a square with a and b on top and c and d below.
            up += [nn.Conv2d(feat, 4 * feat, 3, 1, 1), nn.PixelShuffle(2)]
        # The two doubling steps in order: 48 by 64 pixels become 96 by 128, then 192 by 256, with 64 channels.
        self.upsample = nn.Sequential(*up)
        # The last convolution turns 64 channels into the 3 colours.
        self.conv_last = nn.Conv2d(feat, 3, 3, 1, 1)

    def half(self):
        """Switch to 16-bit numbers, except in the three steps where 16-bit numbers would overflow."""
        # 16-bit numbers halve the memory and make matrix multiplication faster, but they cannot hold values above
        # 65,504. Start by converting every weight to 16 bits.
        super().half()
        # Values in the last block's convolution reach about 1.6 million, so it stays 32-bit.
        self.layers[-1].conv.float()
        # The normalisation after it reads those large values, so it stays 32-bit too.
        self.norm.float()
        # Keep the average colour exact.
        self.mean = self.mean.float()
        # Return the model itself, so that "net = net.half()" works.
        return self

    # Inference only: PyTorch does not need to record the operations for training.
    @torch.no_grad()
    def forward(self, x):
        """Enlarge one RGB image with values from 0 to 1, shape 1 by 3 colours by height by width. Not clipped."""
        # The original height and width, 40 and 60, to crop the result to at the end.
        h0, w0 = x.shape[-2:]
        # Round the height and width up to multiples of 16: 40 becomes 48, and 60 becomes 64.
        H, W = -(-h0 // WS) * WS, -(-w0 // WS) * WS
        # Picture: docs/learning/charts/flow-02-padding.png
        # Pad the image by mirroring it at the bottom edge. For example, rows a, b, c padded to five rows become
        # a, b, c, c, b. The rows go from 40 to 80 by appending the flipped image, and the first 48 are kept.
        x = torch.cat([x, x.flip(2)], 2)[:, :, :H]
        # Do the same at the right edge: the columns go from 60 to 120, and the first 64 are kept.
        x = torch.cat([x, x.flip(3)], 3)[:, :, :, :W]
        # The model's precision: 32-bit, or 16-bit after half().
        dt = self.conv_first.weight.dtype
        # Subtract the average colour and turn the 3 colours into 210 channels: 210 channels by 48 by 64 pixels.
        f0 = self.conv_first((x - self.mean).to(dt))
        # Picture: docs/learning/charts/flow-03-token-table.png
        # Turn the image into a table of 3,072 pixels by 210 channels, stored row by row, and normalise it.
        t = self.patch_embed.norm(f0.flatten(2)[0].t().contiguous())
        # The bias-table row of every pair of pixels in a window, as one long list of 65,536 numbers.
        rpi = self.relative_position_index_SA.view(-1)
        # The mask for shifted layers, made once and used by all of them: 12 windows by 256 by 256.
        mask = shift_mask(H, W, WS // 2).to(x.device, dt)
        # Run the six blocks. The shape stays 3,072 pixels by 210 channels.
        for block in self.layers:
            t = block(t, H, W, rpi, mask)
        # The final normalisation, in its own precision (32-bit), then back to the model's precision.
        t = self.norm(t.to(self.norm.weight.dtype)).to(dt)
        # Turn the table back into an image of 210 channels by 48 by 64 pixels, apply the convolution, and add the
        # features from before the blocks. This long skip connection carries the overall shapes and colours.
        y = self.conv_after_body(t.t().reshape(1, -1, H, W)) + f0
        # Reduce to 64 channels, enlarge to 192 by 256 pixels, and turn the 64 channels into 3 colours.
        y = self.conv_last(self.upsample(self.conv_before_upsample(y)))
        # Picture: docs/learning/charts/flow-10-output.png
        # Add the average colour back, in 32-bit precision, and crop off the padding: 192 by 256 becomes 160 by 240.
        return (y.float() + self.mean)[..., :h0 * self.scale, :w0 * self.scale]


def load(path, device='cpu', half=False):
    """Build the model and fill in the weights from the checkpoint file at path."""
    # For example: load('weights/4xNomosWebPhoto_atd.safetensors', 'mps', half=True) for an Apple graphics card.
    # The safetensors library reads the checkpoint file into a dictionary that maps each weight's name to its values.
    from safetensors.torch import load_file
    # Build the model: 20,260,929 numbers, all still zero.
    net = ATD()
    # Fill in the weights. "strict" means every name must match: no weight missing and none left over.
    net.load_state_dict(load_file(path), strict=True)
    # Move the model to the graphics card (or keep it on the processor), and mark it as not training.
    net = net.to(device).eval()
    # Switch to 16-bit numbers if asked.
    return net.half() if half else net
