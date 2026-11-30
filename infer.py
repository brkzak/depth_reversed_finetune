"""Read the First Letters prize segments in segments/ with reader-v3 or one of its finetunes.

Steps, per segment:
1. Render the segment's surface volume from the public CT scan: 17 layers, one voxel apart, centred on the traced
   surface, with the normals pointing towards the scroll's centre (the umbilicus side). The CT is read at the
   pyramid level nearest 9 um, reader-v3's resolution.
2. Run villa's flat ink inference (``vesuvius.ink_detection.inference.infer``) on it, unchanged: 384 px patches,
   50 % overlap, Hann blend. The model is reader-v3 (https://huggingface.co/domenicor046/reader-v3) or, with
   ``--model``, a finetune of it in ``models/``.
3. Save the raw prediction, the prediction stretched to the full grey range, and the CT on the surface to
   ``output/<scroll>/``.

The tifxyz loading and geometry, the CT reading and the inference are villa's ``vesuvius`` package, imported; the
only step written here is the trilinear sampling of the CT along the normals (villa renders with its C++
``vc_render_tifxyz``).

    uv venv --python 3.14 .venv && uv pip install --python .venv -r requirements.txt

Usage:
    python infer.py                      # every segment in segments/segments.json
    python infer.py NAME ...             # only these (a segment name or a scroll, e.g. PHerc0343)
    python infer.py --direction both     # also read the layers in reverse order (<name>_reader-v3_reverse.*)
    python infer.py --model reader-v3-DR # a finetune: models/reader-v3-DR.pth if finetune.py made it, else downloaded
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
import zarr
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.ndimage import map_coordinates
from vesuvius.ink_detection.inference import infer
from vesuvius.ink_detection.volume_io import open_volume, read_bbox_with_padding
from vesuvius.tifxyz_label_transfer.io import load_surface
from vesuvius.tifxyz_label_transfer.self_render_tifxyz import surface_tile_geometry

HERE = Path(__file__).resolve().parent
SEGMENTS = HERE / "segments"
# reader-v3, pinned by revision.
REPO, REVISION, FILENAME = "domenicor046/reader-v3", "39f626e595304c35c6ef574ffc0b6cc1e0ed44cb", "reader-v3.pth"
# The two depth-reversed finetunes (finetune.py), published on Hugging Face and pinned by revision.
FINETUNES = {
    "reader-v3-DR": ("broekzak/reader-v3-DR", "b013e57e851252468c8b2017896c19db4392bf6e"),
    "reader-v3-DR_SL_5050": ("broekzak/reader-v3-DR_SL_5050", "b2eb4e798ad8ad56ae2c1f58e64ccbfa6754c716"),
}
MODEL_UM = 9.0  # reader-v3 reads ~9 um voxels
LAYERS = 17  # reader-v3's input depth
TILE = 256  # render tile (output pixels)

Image.MAX_IMAGE_PIXELS = None  # the predictions are large images, not decompression bombs


def render(surface, volume, scale: int, umbilicus_xy, flip: bool, workers: int) -> tuple[np.ndarray, np.ndarray]:
    """The surface volume (LAYERS, H, W) uint8 at the volume's level, and its valid mask (H, W).

    ``scale`` = level-0 voxels per voxel of ``volume``; ``umbilicus_xy`` = the scroll's axis in level-0 voxels.
    Positions and normals follow vc_render_tifxyz (villa's ``surface_tile_geometry``); the CT is sampled
    trilinearly. Layer k is k - LAYERS // 2 voxels along the normal."""
    full_h, full_w = surface.full_resolution_shape
    shape = (math.ceil(full_h / scale), math.ceil(full_w / scale))

    # One sign for the whole segment: the normals point towards the scroll's axis (the umbilicus side) on most of
    # it. (The segment's own centroid is no guide: near the centre a segment may curve either way.)
    xyz, normals, valid = surface_tile_geometry(surface, surface.shape, (0, surface.shape[0], 0, surface.shape[1]))
    towards_axis = ((np.asarray(umbilicus_xy, np.float64) - xyz[valid, :2]) * normals[valid, :2]).sum(1) > 0
    sign = (1.0 if towards_axis.mean() >= 0.5 else -1.0) * (-1.0 if flip else 1.0)
    print(f"normals towards the umbilicus at {tuple(round(float(v)) for v in umbilicus_xy)} on "
          f"{max(towards_axis.mean(), 1 - towards_axis.mean()):.0%} of the segment")
    offsets = np.arange(LAYERS, dtype=np.float64) - LAYERS // 2

    out = np.zeros((LAYERS, *shape), np.uint8)
    mask = np.zeros(shape, bool)
    peak = np.iinfo(volume.dtype).max if volume.dtype.kind in "ui" else 255.0

    def tile(bounds):
        r0, r1, c0, c1 = bounds
        xyz, normals, valid = surface_tile_geometry(surface, shape, bounds)
        if not valid.any():
            return
        points = xyz[valid] / scale  # level-0 voxels -> this level's voxels, (N, 3) as x, y, z
        points = points[None] + sign * offsets[:, None, None] * normals[valid][None]  # (LAYERS, N, 3)
        zyx = points[..., ::-1].reshape(-1, 3)
        lo = np.floor(zyx.min(0)).astype(int) - 1
        hi = np.ceil(zyx.max(0)).astype(int) + 2
        for attempt in range(5):  # S3 sometimes drops a connection; fetched chunks stay in the disk cache
            try:
                block, _ = read_bbox_with_padding(volume, (*lo, *hi))
                break
            except Exception as error:  # noqa: BLE001
                if attempt == 4:
                    raise
                print(f"\nCT read failed ({error!r}), retrying")
                time.sleep(2 ** attempt)
        values = map_coordinates(block.astype(np.float32), (zyx - lo).T, order=1, mode="constant", cval=0.0)
        values = np.clip(np.rint(values * (255.0 / peak)), 0, 255).astype(np.uint8).reshape(LAYERS, -1)
        view = out[:, r0:r1, c0:c1]
        view[:, valid] = values
        mask[r0:r1, c0:c1] = valid

    tiles = [(r, min(r + TILE, shape[0]), c, min(c + TILE, shape[1]))
             for r in range(0, shape[0], TILE) for c in range(0, shape[1], TILE)]
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(tile, tiles), 1):
            print(f"\rrender: {i}/{len(tiles)} tiles", end="", flush=True)
    print()
    return out, mask


def normalise(prediction: np.ndarray, mask: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """The prediction stretched to 0..255 between the minimum and the 99.9th percentile on the segment (0 off it).

    The range is the prediction's own, or that of ``reference``: a reverse read is stretched with the range of its
    forward read, so that an empty backside stays dark. Pixels that are exactly 0 are left out of the range: they
    are parts of the segment the model wrote no prediction for."""
    source = prediction if reference is None else reference
    values = source[mask & (source > 0)].astype(np.float32)
    if values.size == 0:
        return np.zeros_like(prediction)
    lo, hi = values.min(), np.percentile(values, 99.9)
    out = np.clip((prediction.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return np.where(mask, np.rint(out), 0).astype(np.uint8)


def infer_segment(entry: dict, args: argparse.Namespace) -> None:
    """Render, infer and save one segment, all at the render level's full resolution (nothing is downsampled)."""
    name, scroll = entry["name"], entry["scroll"]
    voxel_um = float(re.search(r"(\d+(?:\.\d+)?)um", entry["volume"]).group(1))
    level = max(0, round(math.log2(MODEL_UM / voxel_um)))
    print(f"\n{scroll} {name}: {voxel_um} um scan, level {level} ({voxel_um * 2 ** level:.2f} um)")

    work = HERE / "work" / scroll / name
    work.mkdir(parents=True, exist_ok=True)
    surface_zarr, mask_tif = work / "surface_volume.zarr", work / "mask.tif"
    if surface_zarr.exists() and mask_tif.exists() and not args.rerender:
        print(f"using the surface volume rendered earlier ({surface_zarr}); --rerender renders it again")
        layers = zarr.open_array(str(surface_zarr), mode="r")[:]
        mask = tifffile.imread(mask_tif) > 0
    else:
        volume = open_volume(entry["volume"], str(level), cache_dir=HERE / "work" / "ct-cache")
        # The scroll's axis [x, y] in level-0 voxels; the centre of the volume unless the segment gives its own.
        umbilicus_xy = entry.get("umbilicus_xy") or (volume.shape[2] * 2 ** level / 2,
                                                     volume.shape[1] * 2 ** level / 2)
        layers, mask = render(load_surface(SEGMENTS / scroll / name), volume, 2 ** level, umbilicus_xy,
                              bool(entry.get("flip_normals")), args.workers)
        zarr.open_array(str(surface_zarr), mode="w", shape=layers.shape, chunks=(LAYERS, TILE, TILE),
                        dtype=np.uint8, zarr_format=2)[:] = layers
        tifffile.imwrite(mask_tif, mask.astype(np.uint8) * 255)

    model = args.model
    if model == "reader-v3":
        checkpoint = hf_hub_download(REPO, FILENAME, revision=REVISION)
    elif (HERE / "models" / f"{model}.pth").is_file():  # made here by finetune.py
        checkpoint = str(HERE / "models" / f"{model}.pth")
    else:
        repo, revision = FINETUNES[model]
        checkpoint = hf_hub_download(repo, f"{model}.pth", revision=revision)
    prediction = work / f"prediction_{model}.tif"
    infer.main([str(surface_zarr), checkpoint, str(prediction), "--mask-path", str(mask_tif),
                "--overlap", "0.5", "--blend-mode", "hann", "--direction", args.direction,
                "--batch-size", str(args.batch_size), "--num-workers", "0", "--no-compile"])

    out = HERE / "output" / scroll
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(layers[LAYERS // 2]).save(out / f"{name}_surface.png")
    # villa names a single run <prediction>.tif, and the reverse run of --direction both <prediction>_reverse.tif.
    suffixes = {"forward": [""], "reverse": [""], "both": ["", "_reverse"]}[args.direction]
    forward = None  # with --direction both: the forward read, whose grey range the reverse read gets too
    for suffix in suffixes:
        raw = tifffile.imread(work / f"prediction_{model}{suffix}.tif")
        tag = "_reverse" if suffix or args.direction == "reverse" else ""
        tifffile.imwrite(out / f"{name}_{model}{tag}_raw.tif", raw)  # villa's probability x 255, unnormalised
        Image.fromarray(normalise(raw, mask, forward)).save(out / f"{name}_{model}{tag}.png")
        forward = raw if args.direction == "both" else None
        print(f"saved {out / f'{name}_{model}{tag}.png'} ({raw.shape[1]} x {raw.shape[0]} px)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("segments", nargs="*", help="segment names or scrolls (default: all of segments/segments.json)")
    ap.add_argument("--direction", choices=("forward", "reverse", "both"), default="forward",
                    help="layer order the model reads: forward starts on the umbilicus side (default: forward)")
    ap.add_argument("--model", default="reader-v3",
                    help="reader-v3 (default), reader-v3-DR, reader-v3-DR_SL_5050, or another finetune in models/")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8, help="render threads")
    ap.add_argument("--rerender", action="store_true", help="render the surface volume again even if it is in work/")
    args = ap.parse_args()

    if (args.model != "reader-v3" and args.model not in FINETUNES
            and not (HERE / "models" / f"{args.model}.pth").is_file()):
        raise SystemExit(f"no models/{args.model}.pth; finetune.py makes it")
    entries = json.loads((SEGMENTS / "segments.json").read_text())
    unknown = set(args.segments) - {e["name"] for e in entries} - {e["scroll"] for e in entries}
    if unknown:
        raise SystemExit(f"not in segments/segments.json: {sorted(unknown)}")
    if args.segments:
        entries = [e for e in entries if e["name"] in args.segments or e["scroll"] in args.segments]
    for entry in entries:
        if not (SEGMENTS / entry["scroll"] / entry["name"] / "x.tif").is_file():
            raise SystemExit(f"no tifxyz folder segments/{entry['scroll']}/{entry['name']}")
    for entry in entries:
        infer_segment(entry, args)


if __name__ == "__main__":
    main()
