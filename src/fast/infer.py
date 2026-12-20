"""Enlarge images with ATD: four times, or two or three times by shrinking the four-times result.

Large images are processed in tiles, so that memory use does not grow with the size of the image.

    python src/fast/infer.py samples/*_input.png -o out/
    python src/fast/infer.py photo.png -o out/ --fp32 --bench 5
    python src/fast/infer.py painting.jpg -o out/ --scale 2        # four times, then shrunk to two times
    python src/fast/infer.py photo.png --opt ''                    # the official model, no optimisations
The model is the official ATD v1 code with this project's optimisations switched on by flags (atd_arch.py; the Metal kernels
in kernels.py, the CUDA ones in kernels_cuda.py): by default all of them that apply on the device
(docs/performance/optimizations.md).

The comments follow two of the sample images:
  - the parrot, samples/k23_clean_input.png, 192 pixels wide and 128 high, which is small enough to run in one piece;
  - the painting, samples/knitter_input.png, 736 pixels wide and 981 high, which runs in tiles of 384 pixels at --scale 2.
"""
# Reads the command-line options.
import argparse
# Handles file and folder paths.
import pathlib
# Measures how long each image takes.
import time

# Converts between image files and arrays of numbers.
import numpy as np
# PyTorch: tensors and the calculations on the processor or graphics card.
import torch
# The Pillow library reads, writes and resizes image files.
from PIL import Image

# The function that builds the model with a set of optimisation flags and loads the checkpoint, and the flag parser.
from common import build, dtype_of, parse_opt

# The repository's top folder. This file is src/fast/infer.py, so the top folder is two levels up.
ROOT = pathlib.Path(__file__).resolve().parents[2]


def device():
    """Pick the fastest device available."""
    # An NVIDIA graphics card is called 'cuda', an Apple graphics card 'mps', and the main processor 'cpu'.
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def sync(dev):
    """Wait until the graphics card has finished all the work it was given."""
    # PyTorch hands work to the graphics card and carries on without waiting. Timing is only correct if the clock
    # stops after the work has finished, not just after it was handed over.
    if dev == 'cuda':
        # Wait for an NVIDIA graphics card.
        torch.cuda.synchronize()
    elif dev == 'mps':
        # Wait for an Apple graphics card.
        torch.mps.synchronize()


def tiled(net, x, tile, pad):
    """Enlarge an image tile by tile. Each tile is processed with some extra pixels of its surroundings.

    The extra pixels give the model the context it needs near a tile's edges. Only the middle of each result, without
    the extra pixels, is kept, so neighbouring tiles fit together without visible seams and need no blending.
    """
    # Picture: docs/learning/charts/flow-01-tiles.png
    # In the painting's case the image is 981 pixels high and 736 wide, the tiles are 384 pixels, and each tile gets
    # 32 extra pixels on every side. That gives 3 rows of 2 tiles, 6 tiles in all.
    # s is the enlargement, 4; h and w are the height and width, 981 and 736.
    s, (h, w) = net.scale, x.shape[-2:]
    # An empty image for the whole result, filled in tile by tile: 3 colours by 3,924 by 2,944 pixels.
    y = torch.empty(1, 3, h * s, w * s, device=x.device)
    # The top edge of each row of tiles: 0, 384 and 768.
    for t in range(0, h, tile):
        # The left edge of each tile in that row: 0 and 384.
        for l in range(0, w, tile):
            # Where to read, and which part to keep. t0 and l0 are the top and left edges including the extra
            # pixels; b and r are the bottom and right edges of the tile itself. All stay inside the image.
            # For example, the tile with top edge 384 and left edge 384 reads from row 352 and column 352, and
            # keeps everything up to row 768 and column 736 (the right edge of the image).
            t0, l0, b, r = max(t - pad, 0), max(l - pad, 0), min(t + tile, h), min(l + tile, w)
            # Enlarge the tile together with its extra pixels. In the same example this reads rows 352 to 799 and
            # columns 352 to 735, a piece of 448 by 384 pixels, and returns 1,792 by 1,536 pixels.
            part = net(x[..., t0:min(b + pad, h), l0:min(r + pad, w)])
            # Copy only the tile itself into the result, leaving out the enlarged extra pixels. In the example,
            # rows 128 to 1,663 of the piece go to rows 1,536 to 3,071 of the result, and likewise for the columns.
            y[..., t * s:b * s, l * s:r * s] = part[..., (t - t0) * s:(b - t0) * s, (l - l0) * s:(r - l0) * s]
    # The whole enlarged image: 3 colours by 3,924 by 2,944 pixels.
    return y


def main():
    """Read the options, then enlarge each image and save it."""
    # The command-line options. Running ./upscale.sh --help lists them.
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # One or more image files, such as samples/*_input.png.
    p.add_argument('images', nargs='+')
    # The folder to save the results in; it is created if it does not exist.
    p.add_argument('-o', '--out', default='out')
    # The checkpoint file with the model's weights.
    p.add_argument('--weights', default=ROOT / 'weights/4xNomosWebPhoto_atd.safetensors')
    # Which device to run on: cuda, mps or cpu. By default, the fastest one available.
    p.add_argument('--device', default=device())
    # Use 32-bit numbers throughout. By default a graphics card uses 16-bit numbers, which is faster.
    p.add_argument('--fp32', action='store_true', help='full precision (default: fp16 on GPU)')
    p.add_argument('--opt', default=None, help="optimisation flags, e.g. 'O1-O10,K1,K2,K3,K4'; '' for the official model "
                   "(default: O1-O10 and, on the Apple GPU, the Metal kernels K1-K4; on an NVIDIA GPU, O9-C, O10-C and the "
                   "CUDA kernels K1-C to K4-C)")
    # How many times larger the result should be. Below 4, the four-times result is shrunk to that size.
    p.add_argument('--scale', type=int, default=4, choices=(2, 3, 4), help='output scale; below 4, the x4 result is resized down')
    # The tile size in pixels of the input image. Images larger than this are processed in tiles; 0 means never.
    p.add_argument('--tile', type=int, default=384, help='tile size in input pixels for larger images; 0 = never tile')
    # How many extra runs to time for each image, after the first one.
    p.add_argument('--bench', type=int, default=0, metavar='N', help='also time N runs per image after a warm-up')
    # Read the options given. For the painting example: one image, samples/knitter_input.png, and a scale of 2.
    a = p.parse_args()

    # Use 16-bit numbers on a graphics card unless --fp32 was given. The main processor always uses 32-bit numbers.
    half = not a.fp32 and a.device != 'cpu'
    # The optimisations: all of them by default. K1 to K4 are Metal kernels, so they run only on the Apple GPU (mps); K1-C to
    # K4-C are their CUDA versions, with O9-C and O10-C, for an NVIDIA GPU (cuda; compiled on first use, which needs nvcc and
    # ninja and takes about 100 s). O1 is the switch to 16-bit numbers, so it is left out for --fp32 or on the main processor.
    extra = {'mps': ',K1,K2,K3,K4', 'cuda': ',O9-C,O10-C,K1-C,K2-C,K3-C,K4-C'}.get(a.device, '')
    opt = parse_opt(a.opt if a.opt is not None else 'O1-O10' + extra)
    opt = opt if half else opt - {'O1'}
    # Build the model with those flags, load its weights, and move it to the chosen device.
    net = build(opt, a.device, a.weights)
    net.scale = net.upscale
    # The output folder, such as samples/.
    out = pathlib.Path(a.out)
    # Create the output folder, and any folders above it, if they do not exist yet.
    out.mkdir(parents=True, exist_ok=True)
    # Say what is being used, for example: "device mps, fp16, torch 2.14.1".
    # The precision the model actually runs in: fp16 only when O1 is among the flags.
    print(f'device {a.device}, {"fp16" if dtype_of(net) == torch.float16 else "fp32"}, flags {",".join(sorted(opt)) or "none (official)"}, torch {torch.__version__}')
    # Choose how to enlarge each image: in tiles if tiling is on and the image is larger than one tile, otherwise
    # in one piece. The parrot (192 by 128 pixels) runs in one piece, and the painting (736 by 981) in tiles.
    up = lambda x: tiled(net, x, a.tile, 32) if a.tile and max(x.shape[-2:]) > a.tile else net(x)
    # Process each image in turn.
    for f in map(pathlib.Path, a.images):
        # Read the image as red, green and blue values from 0 to 255, with shape 128 rows by 192 columns by
        # 3 colours for the parrot. Put the colours first, add a leading dimension of size 1 (one image), convert
        # to numbers from 0 to 1, and move to the device. The final shape is 1 by 3 by 128 by 192.
        x = torch.from_numpy(np.array(Image.open(f).convert('RGB'))).permute(2, 0, 1)[None].float().div(255).to(a.device, next(net.parameters()).dtype)
        # Start the clock.
        t = time.perf_counter()
        # Enlarge four times. For the parrot, 128 by 192 pixels become 512 by 768.
        y = up(x)
        # Wait for the graphics card to finish before reading the clock.
        sync(a.device)
        # Describe the result, for example: "k23_clean_input.png: 192×128 -> 768×512 in 2.08 s".
        # The first run on a device is slower, because PyTorch prepares the device the first time.
        msg = f'{f.name}: {x.shape[3]}×{x.shape[2]} -> {x.shape[3] * a.scale}×{x.shape[2] * a.scale} in {time.perf_counter() - t:.2f} s'
        # With --bench, repeat the same work several times for a steadier measurement.
        if a.bench:
            # The time of each run, in seconds.
            times = []
            # Repeat the requested number of times.
            for _ in range(a.bench):
                # Start the clock.
                t = time.perf_counter()
                # Do the same work again; the result is not kept.
                up(x)
                # Wait for the graphics card to finish.
                sync(a.device)
                # Record the time, for example 1.69 seconds.
                times.append(time.perf_counter() - t)
            # Report the middle value, which one unusually slow run cannot distort, along with the fastest and the
            # slowest. For example: "then median 1.688 s of 3 (min 1.681, max 1.787)".
            msg += f', then median {sorted(times)[a.bench // 2]:.3f} s of {a.bench} (min {min(times):.3f}, max {max(times):.3f})'
        # Turn the result into an ordinary 8-bit image: limit the values to 0 to 1, put the colours last again
        # (512 by 768 by 3 for the parrot), scale to 0 to 255, round, and copy from the device to main memory.
        img = Image.fromarray((y[0].clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy())
        # If a smaller enlargement was asked for, shrink the four-times result to that size.
        if a.scale != net.scale:
            # Lanczos resampling keeps edges sharp when shrinking. For the painting at --scale 2, 2,944 by 3,924
            # pixels become 1,472 by 1,962.
            img = img.resize((x.shape[3] * a.scale, x.shape[2] * a.scale), Image.LANCZOS)
        # Save under the input's name without "_input", followed by the enlargement. For example,
        # knitter_input.png is saved as knitter_x2.png.
        img.save(out / f'{f.stem.removesuffix("_input")}_x{a.scale}.png')
        # Print the description now, rather than when the program ends.
        print(msg, flush=True)


# Run main() only when this file is run as a program, not when another file imports it.
if __name__ == '__main__':
    main()
