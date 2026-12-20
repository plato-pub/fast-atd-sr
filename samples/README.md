# Sample images: sources and copyright

## The knitter: `knitter_*`

| File | What |
|---|---|
| `knitter_input.png` | A photograph of the painting below. The benchmark tile is cut from it (see [optimizations.md](../docs/performance/optimizations.md#how-performance-is-measured)) |
| `knitter_x2.png`, `knitter_compare.png` | Made from `knitter_input.png` by this project's model |

The painting is *The Little Knitter* (*La petite tricoteuse*) by William-Adolphe Bouguereau (1825–1905), oil on canvas, signed
and dated 1882 on the ledge. A photograph of it is on Wikimedia Commons:
[File:William-Adolphe Bouguereau (1825-1905) - The Little Knitter (1882).jpg](https://commons.wikimedia.org/wiki/File:William-Adolphe_Bouguereau_(1825-1905)_-_The_Little_Knitter_(1882).jpg).
The source of this copy is not recorded.

**Status: public domain.** The artist died in 1905, so the copyright on the painting has expired everywhere, including under
terms of the author's life plus 100 years. A faithful photograph of a flat public-domain work does not create a new copyright
in the United States (*Bridgeman Art Library v. Corel Corp.*, 1999) or in the European Union (Directive (EU) 2019/790,
Article 14). The same applies to the crops and enlargements in this repository, including
[`docs/images/knitter-face-before-after.jpg`](../docs/images/knitter-face-before-after.jpg).

## The parrot: `k23_*`

| File | What |
|---|---|
| `k23_original.png` | Image 23 of the Kodak Lossless True Color Image Suite, 768 × 512 |
| `k23_clean_input.png` | The same, downscaled 4× (bicubic) to 192 × 128: the model's input in the quality check |
| `k23_noise_JPEG_input.png` | A degraded input with JPEG artefacts, made from the same image |
| `k23_clean_ATD.png`, `k23_noise_JPEG_ATD.png`, `k23_compare.png` | Made from these inputs by this project's model |

**Status: widely used and generally understood to be free to use, but with no formal licence.** The 24 Kodak images have been a
standard test set in image-compression and restoration research for decades. They are commonly described as released by the
Eastman Kodak Company for unrestricted usage (for example on the
[Hugging Face copy of the suite](https://huggingface.co/datasets/Freed-Wu/kodak)), but no licence document from Kodak is
known. They are used here, as in that research, only as a test image.
