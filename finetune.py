"""Depth-reversed finetuning of reader-v3.

Ink sits on one face of the papyrus. A surface volume read with its layers in reverse order is the same sheet seen
from the other side, where there is nothing to read. So a reversed surface volume is a free negative: every pixel
of it can be labelled "no ink". Finetuning on these teaches the model that ink must come from the depth order of
the scan and not from the pattern in the sheet alone.

Two ways to pick the backsides, both in batches of 8 from reader-v3's own training set:

    Reader-v3-DR          5 letters + 3 backsides of 3 other patches of the training set
    Reader-v3-DR_SL_5050  4 letters + the backsides of those same 4 letters

A backside is the patch with its layers reversed and turned 90 degrees in the sheet, labelled no ink everywhere.
The turn is there because the fibres of a sheet's two faces run at right angles: without it the model would learn
"vertical fibres on top: no ink, horizontal: ink" instead of the depth order.
It is made from the raw crop, before villa's regular pipeline (normalisation and augmentation), which then treats
it like any other sample.

Everything else is villa's training (``vesuvius.ink_detection.training.train``) on reader-v3's own config: the
only code added is ``DepthReversedDataset`` below, and the only settings changed are in ``finetune_config``.

    python prepare_training_data.py          # once: reader-v3's training set
    python finetune.py DR                    # -> models/reader-v3-DR.pth
    python finetune.py DR_SL_5050            # -> models/reader-v3-DR_SL_5050.pth
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from vesuvius.ink_detection.data import dataset as villa_dataset
from vesuvius.ink_detection.data.dataset import InkDataset
from vesuvius.ink_detection.training import train

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
# reader-v3, pinned by revision: the model that is finetuned.
REPO, REVISION, FILENAME = "domenicor046/reader-v3", "39f626e595304c35c6ef574ffc0b6cc1e0ed44cb", "reader-v3.pth"

BATCH_SIZE = 8
BACKSIDES = {"DR": 3, "DR_SL_5050": 4}  # backsides in a batch of 8; the rest are letters
STEPS = 1000
SEED = 2023


def backside(crop_zyx: np.ndarray) -> np.ndarray:
    """The same papyrus seen from the other side: layers in reverse order, turned 90 degrees in the sheet."""
    return np.rot90(crop_zyx[::-1], axes=(1, 2)).copy()


class DepthReversedDataset(InkDataset):
    """villa's training dataset; some samples of every training batch are backsides, labelled no ink."""

    variant = "DR"  # or "DR_SL_5050"; set by main()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.variant = DepthReversedDataset.variant  # on the instance, so the data-loader workers get it
        self.sides = ("front",)

    def __getitems__(self, patches: list[int]) -> list[dict]:
        """One batch. ``patches`` is what villa's sampler drew: 8 patches, one per scroll, as for reader-v3."""
        if not self.do_augmentations:  # villa's patch discovery and validation: unchanged
            return [self[patch] for patch in patches]
        if self.variant == "DR":
            # 5 patches stay letters; 3 other patches of the training set become backsides.
            reversed_ones = set(random.sample(patches, BACKSIDES["DR"]))
            sides = {patch: ("back",) if patch in reversed_ones else ("front",) for patch in patches}
        else:
            # 4 patches, each as the letter and as its own backside.
            sides = {patch: ("front", "back") for patch in random.sample(patches, BACKSIDES["DR_SL_5050"])}
        batch = []
        for patch in sides:
            self.sides = sides[patch]
            batch.extend(self[patch])  # villa reads the crop, then calls _tensor_sample below
        return batch

    def _tensor_sample(self, patch, image, image_valid_slices, labels, supervision, surface_mask):
        """villa's regular pipeline (normalise, augment) on the raw crop, on its backside, or on both."""
        regular = super()._tensor_sample
        if not self.do_augmentations:
            return regular(patch, image, image_valid_slices, labels, supervision, surface_mask)
        samples = []
        if "back" in self.sides:
            valid = np.zeros(image.shape, bool)  # where the crop has CT (all of it, unless it hangs over an edge)
            valid[image_valid_slices] = True
            samples.append(regular(
                patch, backside(image), backside(valid),
                np.zeros_like(labels),  # no ink anywhere ...
                np.full_like(supervision, 255),  # ... and every pixel counts in the loss
                surface_mask,
            ))
        if "front" in self.sides:
            samples.append(regular(patch, image, image_valid_slices, labels, supervision, surface_mask))
        return samples


def finetune_config(mode: str) -> dict:
    """reader-v3's training config (data/train_config.json) with the finetune's settings."""
    config = json.loads((DATA / "train_config.json").read_text())
    scrolls = list(config["fixed_scroll_prior"]["target_batch_counts"])
    config.update({
        "checkpoint": hf_hub_download(REPO, FILENAME, revision=REVISION),  # start from reader-v3
        "weights_only": True,
        "num_iterations": STEPS,
        "batch_size": BATCH_SIZE,
        # reader-v3 drew 10 patches a batch (3 of PHerc0139, 1 of each other scroll); 8 is one per scroll.
        "fixed_scroll_prior": {"seed": SEED, "target_batch_counts": {scroll: 1 for scroll in scrolls}},
        "learning_rate": config["learning_rate"] / 2,  # half of reader-v3's
        "seed": SEED,
        "save_every": STEPS,  # one checkpoint, at the end
        "val_every": STEPS + 1,  # no validation in 1000 steps
        "out_dir": str(DATA / "runs" / f"reader-v3-{mode}"),
        "dataloader_workers": 8,
        "pin_memory": torch.cuda.is_available(),
    })
    if not torch.cuda.is_available():
        config["mixed_precision"] = "no"  # reader-v3 trained in fp16 on CUDA
    return config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=sorted(BACKSIDES), help="how the backsides are picked")
    mode = ap.parse_args().mode

    config = finetune_config(mode)
    run = Path(config["out_dir"])
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(config, indent=1))
    print(f"Reader-v3-{mode}: {STEPS} steps, batch {BATCH_SIZE} = {BATCH_SIZE - BACKSIDES[mode]} letters + "
          f"{BACKSIDES[mode]} backsides, learning rate {config['learning_rate']}, seed {SEED}")

    # The one change to villa's training: its dataset is replaced by the one above.
    DepthReversedDataset.variant = mode
    villa_dataset.InkDataset = DepthReversedDataset
    train.main([str(run / "config.json")])  # shows villa's progress bar

    # Publishable checkpoint, in reader-v3's own format (weights and config, no optimizer state).
    checkpoint = torch.load(run / f"ckpt_{STEPS:06}.pth", map_location="cpu", weights_only=False)
    (HERE / "models").mkdir(exist_ok=True)
    out = HERE / "models" / f"reader-v3-{mode}.pth"
    torch.save({key: checkpoint[key] for key in ("model", "config", "step")}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
