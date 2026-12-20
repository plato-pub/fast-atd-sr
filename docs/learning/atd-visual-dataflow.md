# How ATD moves image data around, in pictures

These pictures show what the code in [`code/atd.py`](code/atd.py) and [`src/fast/infer.py`](../../src/fast/infer.py) does to an image, step by step, using real data
from the model. Each one goes with a comment in [`atd.py`](code/atd.py) or
[`infer.py`](../../src/fast/infer.py), which says "Picture:" followed by the file name.

The example is the one the comments in `atd.py` follow: a photo 40 pixels high and 60 wide. Here it is the girl's face from
[`samples/knitter_input.png`](../../samples/knitter_input.png): a 300 by 200 pixel area of the painting, shrunk five times.
Every picture except the first is drawn from this photo, by
[`make_data_flow_figures.py`](charts/make_data_flow_figures.py). It runs the real model with the real checkpoint and records what
some steps receive or produce. To draw them again:

```bash
.venv/bin/python docs/learning/charts/make_data_flow_figures.py
```

For the ideas behind each step, see the [transformer SR tutorial](transformer-sr-tutorial.md), sections 4 to 6, and for ATD's three attentions, [ATD on the Attention Kernel](gpu-attention-kernel-atd-tutorial.md).

## 1. Tiles

![The painting cut into six tiles, and the area one tile reads](charts/flow-01-tiles.png)

`infer.py`, function `tiled`. A large image is enlarged one tile at a time, so that memory use does not grow with the size of the
image. The painting, 736 by 981 pixels, becomes 3 rows of 2 tiles of up to 384 by 384.

Each tile is read with 32 extra pixels on every side that lies inside the image (the white outline for tile 3). These give the
model the surroundings it needs near the tile's edges. Only the tile itself (the coloured part on the right) is kept, so the
tiles fit together without visible seams.

## 2. Mirror padding

![The 40 by 60 photo, and the same photo padded to 48 by 64](charts/flow-02-padding.png)

`atd.py`, `ATD.forward`. Window attention needs both sides of the image to be multiples of 16, so 40 by 60 is padded to
48 by 64. The new rows and columns repeat the image backwards from its edge, like a mirror: rows a, b, c padded to five rows
become a, b, c, c, b. The padding is cropped off again at the very end (picture 10).

## 3. The token table

![The padded image with image rows 0 and 1 outlined, and the first 136 rows of the real token table](charts/flow-03-token-table.png)

`atd.py`, `ATD.forward`. Before the transformer layers start, the image becomes a table.

**From 3 colours to 210 channels.** A pixel's 3 colours say too little for the model to work with. The first convolution
(`conv_first`) replaces them with 210 numbers per pixel, called **channels**, each computed from the pixel and its 3 by 3
neighbourhood. One pixel's 210 numbers are its **token**: the model's description of that pixel, which every layer then refines.

**One row per pixel.** The model stores the tokens as a table of 3,072 rows (48 × 64 pixels) by 210 columns, one row per pixel.
This is the shape every linear layer and every attention needs: a linear layer multiplies the whole table by one 210-column weight
matrix, treating each pixel's row the same way.

**Rows in reading order.** Row 0 is the top-left pixel. Rows 0 to 63 are image row 0, left to right (red in the picture); rows
64 to 127 are image row 1 (blue); and so on down to row 3,071, the bottom-right pixel. In general, pixel (y, x) is table row
y × 64 + x.

**Reading the picture.** On the right is the real table, measured in this run: the first 136 rows, each a line of 210 cells
(red positive, blue negative). The narrow strip beside it is each pixel's colour. Most columns run straight down because
neighbouring pixels in the white background have nearly the same token; where the strip turns dark (the hair at the top), the
pattern across the row changes too.

**Why reading order matters.** Because 64 consecutive rows are one image row, the same numbers in memory can also be read as an
image of 48 by 64 pixels with 210 channels each, without moving anything. The code switches between the two with `view`, which
only changes how the numbers are read; window attention does this before cutting the image into windows (section 4). The
convolutions are different: they want each channel stored as a whole image, so going into the table, out of it at the end, and
through the convolution that closes each block costs a copy. The feed-forward network avoids its copy by producing that layout
directly (section 9).

## 4. partition and unpartition

![The image with its 12 windows numbered, the windows taken apart, and the result of partition as 12 rows of 256 pixels](charts/flow-04-partition.png)

`atd.py`, functions `partition` and `unpartition`. Window attention lets each pixel look only at the other pixels in its
16 by 16 window. `partition` rearranges the image so that each window becomes one row of 256 pixels, read row by row within
the window. Attention can then treat the 12 windows as 12 independent lists. The repeating stripes in the bottom panel are
the window's 16 rows, side by side. `unpartition` reverses this exactly; the script checks that the image comes back unchanged.

## 5. The shift and its mask

![The image rolled up and left by 8, the 9 regions of the mask, and window 11 with two of its pixels and its mask](charts/flow-05-shift-and-mask.png)

`atd.py`, `Layer.forward` and `shift_mask`.

**Why shift.** Windows have fixed borders, so a pixel just left of a border never sees the pixel just right of it. Every second
layer therefore moves the image up and to the left by 8 pixels before cutting it into windows: the borders now fall in the middle
of the previous windows, and pixels on either side of an old border share a window.

**The problem the shift creates.** The image is rolled, not padded: the 8 rows that leave at the top come back in at the bottom,
and the 8 columns that leave at the left come back in at the right (outlined in pink, top left). So the bottom row of windows
now holds the bottom of the image (rows 40 to 47, the mirror padding below the chin) right next to its top (rows 0 to 7, the
top of the head). They are neighbours only
because of the roll, not in the photo, and should not attend to each other.

**The mask.** Attention scores every pair of pixels in a window, then softmax turns the scores into weights. The mask is a number
added to each score first: 0 for an allowed pair, −100 for a blocked one. A score lowered by 100 gets a weight of practically
zero, so a blocked pixel contributes nothing.

**Which pairs are blocked: the 9 regions** (top right). Each pixel of the rolled image gets a region number from where it came
from: 0 if it never wrapped, other numbers for the strips that wrapped vertically, horizontally or both, and for the strips next
to them. Two pixels may attend to each other only if they have the same region. Windows 0, 1, 2, 4, 5 and 6 lie wholly in
region 0, so nothing in them is blocked; only the bottom row and right-hand column of windows hold more than one region.

**One window, two pixels** (bottom row). Window 11, bottom right, holds four regions of 8 by 8 pixels each:

- The **red pixel** is in region 4, so it may attend only to the 64 pixels of region 4 (in colour); the other 192 are blocked
  (dark).
- The **blue pixel** is in region 8, so it may attend only to the 64 pixels of region 8.

**The whole mask of a window** (bottom right) is a table of 256 by 256: one row for each pixel that looks, one column for each
pixel it might look at, white for allowed and black for blocked. A pixel's row number is its position in the window in reading
order: (y, x) is row y × 16 + x, so the red pixel at (2, 3) is row 35, and the blue pixel at (12, 13) is row 205. Each row is just
the pixel's map from the previous panels, flattened into one line of 256.

That flattening is where the pattern comes from. The red pixel's row has 64 white cells, in blocks of 8: one block per window
row, since in each of the window's top 8 rows only the first 8 pixels are in region 4. Rows 0 to 127 (the window's top half)
are all like this, with white only in the top half of the columns; rows 128 to 255 see only the bottom half.

Other windows have fewer regions:

| Window | Position | Regions | Pairs blocked |
|---|---|---:|---:|
| 0 | top left, untouched | 1 | none |
| 3 | right-hand column | 2 (left and right halves) | 32,768 of 65,536 |
| 8 | bottom row | 2 (top and bottom halves) | 32,768 of 65,536 |
| 11 | bottom right, wrapped both ways | 4 | 49,152 of 65,536 |

## 6. Token dictionary attention

![How strongly each pixel weights four of the dictionary's tokens](charts/flow-06-dictionary-similarity.png)

`atd.py`, `Layer.forward`, token dictionary attention. Each block has a **dictionary** of 128 learned tokens, vectors of 210 channels
like a pixel's. Every pixel is compared with all 128: the cosine similarity of the two after each is projected to 20 numbers, times
a learned factor per token, then a softmax. The result is a **similarity table** of 3,072 pixels × 128 tokens, each row a set of
weights adding up to 1.

**What the picture shows.** Each map is one column of the table drawn as an image: how much every pixel weights one token. The four
tokens are the ones that win the most pixels in block 1 (the first layer): token 89 wins 1,390 pixels, 90 wins 1,035, 88 wins 559,
97 wins 70. Each token responds to different content: 88 to the background, 97 to the hair and the outline of the face, and 89 and
90 to the face, split between its lit and its shaded side.

**Read the colours with care.** Each map is stretched to its own range, so the contrast is exaggerated. The real weights are small:

| Token | Lowest weight | Highest weight |
|---|---:|---:|
| 89 | 0.012 | 0.025 |
| 90 | 0.015 | 0.024 |
| 88 | 0.002 | 0.023 |
| 97 | 0.003 | 0.021 |

With all 128 tokens weighted equally, each would get 0.0078. A pixel's largest weight is typically only 0.022, about 3 times
that, so in this layer each pixel draws on a broad blend of many tokens rather than picking one.

**The table is used three times:**

1. **Output:** each pixel's weighted sum of the tokens' values, added to the layer's result with the other two attentions.
2. **Category:** the token with the largest weight, used by category attention (section 7).
3. **Dictionary update:** at the end of the layer, each token moves toward the pixels that weight it most, so the dictionary adapts to
   this image (ADR).

## 7. Categories, sorting and groups

![For blocks 1 and 6: each pixel coloured by its category, and where each of the 12 groups' 256 pixels are](charts/flow-07-categories.png)

`atd.py`, `Layer.forward`, category attention. Three steps turn categories into groups:

1. **Categorise:** each pixel gets the number of its best token from step 6, 0 to 127 (left panels; the colours are arbitrary,
   one per token).
2. **Sort** the 3,072 pixels by that number. The sort is stable, so pixels with the same category keep reading order.
3. **Cut** the sorted list into 12 groups of 256. Each group is one list for attention, like a window.

The 12 small maps show where each group's 256 pixels sit in the image (in colour; the rest is dark), with how many categories it
holds.

**Block 1** uses only 8 categories, which follow visible content: background, hair, skin, shadow.

- **A large category becomes horizontal bands.** The face's category holds about 1,000 pixels, so it fills four groups, 3 to 6.
  Because the sort keeps reading order, each is a band of about 8 image rows: group 3 is the forehead, 4 the eyes, 5 the nose,
  6 the mouth and chin. Another category, mostly hair, does the same in groups 8 to 10. These groups hold similar pixels, but from a band,
  not from all over the image.
- **Group 1** is a single category too: the background at the left edge.
- **Groups mix categories at the cuts.** Groups 0, 2, 7 and 11 hold the end of one category and the start of the next, 2 to 4
  categories each: group 0, for example, joins background with the few pixels of the eyes and mouth.

**Block 6** uses 87 categories, and they no longer follow visible content (left panel).

- **The background is still one large category**, so groups 4 to 7 are again horizontal bands, one category each.
- **Groups 1, 2 and 9 to 11 are spread over the whole image, but mix 14 to 20 small categories each.** Many categories hold only a few
  pixels, so a group of 256 collects a dozen or more of them. These are the only groups that really reach across the image, and
  their pixels have the least in common.

**Why block 1 is regular and block 6 is not.** Not because block 6's choices are close calls; they are less so. Measured on
this photo, for the first layer of each block:

| Block, layer | Categories used | Typical weight of the best token | Typical lead over the second | Pixels with a near-tie (lead < 0.01) |
|---|---:|---:|---:|---:|
| 1, 1 | 8 | 0.022 | 0.0015 | 100% |
| 6, 1 | 87 | 0.073 | 0.0218 | 32% |

With all 128 tokens weighted equally, each would get 0.0078. So in block 1 every pixel barely prefers its token, and the winner is
decided by small differences that change smoothly with the features. At block 1 the features are still close to the image (one
convolution in), so the winner changes only where the appearance does. After 30 layers, the features describe the fine detail the
network is reconstructing, which changes from pixel to pixel even inside the face; the flat background has none, and stays one
category. This is an interpretation that fits the numbers, not a tested cause.

Category use also changes a lot between layers: in this run, block 5's fifth layer puts nearly every pixel in just 2 categories,
with a typical best weight of 0.82.

So in this example, groups gather similar pixels from a band when a category is large, and pixels from across the image only when
they mix many small categories. The [ATD attention tutorial](gpu-attention-kernel-atd-tutorial.md) discusses what this means.

## 8. The relative position bias

![The learned bias tables of the 6 heads, the bias for one pixel, and all 65,536 pairs for one head](charts/flow-08-position-bias.png)

`atd.py`, `Layer.__init__` and `Layer.forward`, window attention. Each head learns one number for every possible offset
between two pixels of a window: 31 by 31 offsets (top row). Window attention adds it to the score of each pair of pixels.

For one pixel, its row of the table gives the bias towards every other pixel of the window (bottom left). Looking up all
256 by 256 pairs gives the full bias of a window (bottom right). Its diagonal stripes appear because pairs with the same
offset share one number.

## 9. The feed-forward network's channels-first table

![The feed-forward table as rows of channels, and the same rows read as images](charts/flow-09-ffn-channels.png)

`atd.py`, `Layer.forward`, feed-forward network. The first linear layer is written so that it produces a table with one
row per channel (top), instead of one row per pixel. Each row then holds one channel for all 3,072 pixels in reading order,
which is exactly an image of 48 by 64 (bottom). The 5 by 5 convolution needs this layout, and it costs no copying. The
earlier version transposed the table instead, which cost 11 ms per layer on the RTX 2080 Ti in the first round of work.

## 10. Enlarging and cropping

![The input, the enlarged image with the padding still on, and the cropped result](charts/flow-10-output.png)

`atd.py`, `ATD.forward`. The model enlarges the whole padded image four times, to 192 by 256 pixels, including the mirrored
padding at the bottom and right. The last line crops it back to four times the original size, 160 by 240 (inside the red
outline).
