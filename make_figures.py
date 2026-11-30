"""Make the README's figures and numbers from what infer.py left in output/ and work/.

    python make_figures.py    # -> figures/batches.png, figures/<scroll>_<n>.jpg, figures/numbers.json

``batches.png`` illustrates the two finetunes' batches. Per segment there is one comparison image: the CT on the
surface and the predictions of the three models, layers read forward and in reverse. Every prediction is shown
normalised as infer.py saves it: stretched between the minimum and the 99.9th percentile of that model's forward
read on the segment (pixels the model wrote no prediction for, exactly 0, left out).
``numbers.json`` has, per segment, model and direction, the share of the papyrus predicted as ink (probability >= 0.5
in the raw prediction).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw, ImageFont

from finetune import backside

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
MODELS = ("reader-v3", "reader-v3-DR", "reader-v3-DR_SL_5050")
DIRECTIONS = {"forward": "", "reverse": "_reverse"}
FONT, SMALL = ImageFont.load_default(size=24), ImageFont.load_default(size=18)
BACKGROUND, TEXT = (255, 255, 255), (20, 20, 20)
LETTER, BACK = (30, 130, 60), (200, 90, 20)  # frame colours in batches.png

Image.MAX_IMAGE_PIXELS = None


def panel(array: np.ndarray, width: int, title: str) -> Image.Image:
    """A grey image scaled to ``width`` with a title above it."""
    image = Image.fromarray(array).convert("RGB")
    image = image.resize((width, max(1, round(image.height * width / image.width))), Image.LANCZOS)
    out = Image.new("RGB", (width, image.height + 34), BACKGROUND)
    ImageDraw.Draw(out).text((2, 2), title, fill=TEXT, font=FONT)
    out.paste(image, (0, 34))
    return out


def grid(rows: list[list[Image.Image | None]], gap: int = 14) -> Image.Image:
    """Panels in rows and columns on a white sheet."""
    cells = [cell for row in rows for cell in row if cell]
    width, height = max(c.width for c in cells), max(c.height for c in cells)
    out = Image.new("RGB", (len(rows[0]) * (width + gap) + gap, len(rows) * (height + gap) + gap), BACKGROUND)
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if cell:
                out.paste(cell, (gap + c * (width + gap), gap + r * (height + gap)))
    return out


def segment_figures() -> dict:
    """One comparison image per segment; returns the ink shares."""
    numbers = {}
    counts: dict[str, int] = {}
    for entry in json.loads((HERE / "segments" / "segments.json").read_text()):
        scroll, name = entry["scroll"], entry["name"]
        mask = tifffile.imread(HERE / "work" / scroll / name / "mask.tif") > 0
        ct = np.asarray(Image.open(HERE / "output" / scroll / f"{name}_surface.png"))
        wide = mask.shape[1] > 2 * mask.shape[0]
        width = 1100 if wide else 520
        panels, shares = {}, {}
        for model in MODELS:
            for direction, suffix in DIRECTIONS.items():
                raw = tifffile.imread(HERE / "output" / scroll / f"{name}_{model}{suffix}_raw.tif")
                share = float((raw[mask] >= 128).mean())
                shares[f"{model} {direction}"] = share
                normalised = np.asarray(Image.open(HERE / "output" / scroll / f"{name}_{model}{suffix}.png"))
                panels[model, direction] = panel(normalised, width, f"{model}, {direction}: {share:.2%} ink")
        ct_panel = panel(ct, width, "CT on the surface")
        if wide:  # strips: one row per model, forward left and reverse right
            rows = [[ct_panel, None]] + [[panels[model, d] for d in DIRECTIONS] for model in MODELS]
        else:  # one row per direction, one column per model
            rows = [[ct_panel if d == "forward" else None] + [panels[model, d] for model in MODELS]
                    for d in DIRECTIONS]
        counts[scroll] = counts.get(scroll, 0) + 1
        figure = f"{scroll}_{counts[scroll]}.jpg"
        grid(rows).save(FIGURES / figure, quality=88)
        numbers[name] = {"scroll": scroll, "winner": entry["winner"], "figure": figure, "ink_share": shares}
        print(f"figures/{figure}: {name}")
    return numbers


def batches_figure() -> None:
    """The two finetunes' batches, drawn with 8 crops of the PHerc0846B prize segment (not training data)."""
    scroll = "PHerc0846B"
    name = next(e["name"] for e in json.loads((HERE / "segments" / "segments.json").read_text())
                if e["scroll"] == scroll)
    volume = zarr.open_array(str(HERE / "work" / scroll / name / "surface_volume.zarr"), mode="r")
    ink = tifffile.imread(HERE / "output" / scroll / f"{name}_reader-v3_raw.tif")
    # The 8 non-overlapping 384 px patches with the most predicted ink: there is something to see in them.
    size, tile = 384, 150
    corners = [(y, x) for y in range(0, ink.shape[0] - size, size) for x in range(0, ink.shape[1] - size, size)]
    corners = sorted(corners, key=lambda yx: -float(ink[yx[0]:yx[0] + size, yx[1]:yx[1] + size].mean()))[:8]
    crops = [np.asarray(volume[:, y:y + size, x:x + size]) for y, x in corners]
    layer = 4  # a layer off the middle: the backside then shows a different one (layer 12 of the front)

    def sample(index: int, back: bool) -> Image.Image:
        crop = backside(crops[index]) if back else crops[index]
        colour = BACK if back else LETTER
        out = Image.new("RGB", (tile + 12, tile + 62), BACKGROUND)
        draw = ImageDraw.Draw(out)
        draw.rectangle((0, 0, tile + 11, tile + 11), fill=colour)
        out.paste(Image.fromarray(crop[layer]).convert("RGB").resize((tile, tile), Image.LANCZOS), (6, 6))
        patch = "ABCDEFGH"[index]
        draw.text((4, tile + 14), f"backside of {patch}" if back else f"patch {patch}", fill=colour, font=SMALL)
        draw.text((4, tile + 36), "label: no ink" if back else "label: its ink", fill=TEXT, font=SMALL)
        return out

    batches = {
        "Reader-v3-DR: 5 patches + the backsides of 3 other patches":
            [sample(i, False) for i in range(5)] + [sample(i, True) for i in range(5, 8)],
        "Reader-v3-DR_SL_5050: 4 patches + their own backsides":
            [sample(i, back) for i in range(4) for back in (False, True)],
    }
    step = tile + 12 + 14
    out = Image.new("RGB", (8 * step + 14, 2 * (tile + 62 + 60) + 10), BACKGROUND)
    draw = ImageDraw.Draw(out)
    for row, (title, samples) in enumerate(batches.items()):
        top = 10 + row * (tile + 62 + 60)
        draw.text((14, top), title, fill=TEXT, font=FONT)
        for column, image in enumerate(samples):
            out.paste(image, (14 + column * step, top + 40))
    out.save(FIGURES / "batches.png")
    print("figures/batches.png")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    batches_figure()
    (FIGURES / "numbers.json").write_text(json.dumps(segment_figures(), indent=1))


if __name__ == "__main__":
    main()
