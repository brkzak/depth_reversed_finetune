"""Get reader-v3's training set and write a villa training config that reads it from this machine.

reader-v3 trained on 99 segment representations of 8 scrolls, in 13 dataset groups (its ``train_config.json``).
Everything is public, in four places:

    what                                   segments  from
    -------------------------------------  --------  ------------------------------------------------------------
    labels of the team's ink_9um corpus          22  Hugging Face bucket scrollprize/datasets, ink_9um/labels
    dense pseudo-labels on that corpus            7  huggingface.co/domenicor046/ink9um-dense-labels
    dense native labels (reader-v2-labels)       70  huggingface.co/datasets/domenicor046/reader-v2-labels
    surface volumes (the CT under the labels)    99  s3://vesuvius-challenge-open-data (public)

The 75 native 8-9 um surface volumes are read from the bucket while training (villa streams and caches them).
The other 24 are the team's 2.4 um renders pooled to ~9.6 um: villa's ``prepare_9um_isotropic_input`` builds
them here, once (about 5 GB of download and 1 GB on disk each).

    python prepare_training_data.py            # everything; skips what is already there
    python prepare_training_data.py --no-9um   # labels and config only; finetune.py then fails on the 24

Writes ``data/train_config.json``: reader-v3's own config with only its paths changed.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tarfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download, list_bucket_tree
from huggingface_hub.utils import build_hf_headers
from vesuvius.ink_detection.config import TrainingConfig, resolve_training_mapping
from vesuvius.ink_detection.data.dataset import InkDataset
from vesuvius.ink_detection.data.patch_cache import patch_cache_path, save_patch_cache
from vesuvius.ink_detection.data.patch_finding_default import find_segment_patches
from vesuvius.ink_detection.data.segment import gather_segments
from vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input import prepare_isotropic_input
from vesuvius.ink_detection.training.train import training_dataset_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
S3 = "s3://vesuvius-challenge-open-data/"  # public; villa reads it without credentials
TEAM_BUCKET = "scrollprize/datasets"
# reader-v3's training config, pinned by commit.
READER_V3_CONFIG = ("https://raw.githubusercontent.com/DomRusso2/reader-v3/"
                    "4a9f1c633d2f30d9b522922ec1cb52c082013183/train_config.json")


_CONTENT: dict[str, bytes] = {}  # content hash -> file bytes, shared by all segments


def fetch_team_labels(folder: str, segment: str, target: Path) -> None:
    """Download one segment's label zarrs from the team's bucket.

    A label zarr is thousands of chunk files and nearly all are the same empty chunk; the bucket limits
    anonymous downloads to 10 files a second. The listing gives every file's content hash, so each distinct
    content is downloaded once and written to every file that has it."""
    if (target / ".complete").exists():
        return
    prefix = f"ink_9um/labels/{folder}/{segment}"
    files = [entry for entry in list_bucket_tree(TEAM_BUCKET, prefix=prefix, recursive=True)
             if hasattr(entry, "size")]
    one_per_content = {entry.xet_hash: entry.path for entry in files if entry.xet_hash not in _CONTENT}
    session = requests.Session()
    session.headers.update(build_hf_headers())

    def fetch(item: tuple[str, str]) -> None:
        content_hash, path = item
        while True:
            reply = session.get(f"https://huggingface.co/buckets/{TEAM_BUCKET}/resolve/{path}", timeout=60)
            if reply.status_code != 429:
                break
            time.sleep(float(reply.headers.get("retry-after", 30)) + 1)  # the rate limit's window
        reply.raise_for_status()
        _CONTENT[content_hash] = reply.content

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(fetch, one_per_content.items()))
    for entry in files:
        file = target / entry.path.removeprefix(prefix + "/")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(_CONTENT[entry.xet_hash])
    (target / ".complete").touch()
    print(f"  {folder}/{segment}: {len(files)} files, {len(one_per_content)} downloaded", flush=True)


def fetch_labels(config: dict) -> dict[str, Path]:
    """Download the three label sets; return the folder that replaces each of reader-v3's label folders."""
    downloads = DATA / "downloads"
    team = DATA / "labels" / "ink_9um"
    print("team ink_9um labels (Hugging Face bucket scrollprize/datasets) ...")
    for dataset in config["datasets"]:
        folder = dataset["segments_path"].rsplit("/", 1)[1]
        if "/ink9um/labels/" in dataset["segments_path"]:
            for segment in dataset["segments"]:
                fetch_team_labels(folder, segment, team / folder / segment)
    for repo, repo_type, tar_name in (
            ("domenicor046/ink9um-dense-labels", "model", "ink9um-dense-pseudolabels.tar"),
            ("domenicor046/reader-v2-labels", "dataset", "reader-v2-dense-native-labels.tar")):
        target = DATA / "labels" / tar_name.removesuffix(".tar")
        if not target.exists():
            print(f"{repo} ...")
            tar = hf_hub_download(repo, tar_name, repo_type=repo_type, local_dir=downloads / repo.split("/")[1])
            with tarfile.open(tar) as archive:
                archive.extractall(target, filter="data")
    hf_hub_download("domenicor046/reader-v2-labels", "manifest.csv", repo_type="dataset",
                    local_dir=downloads / "reader-v2-labels")
    dense = DATA / "labels" / "reader-v2-dense-native-labels" / "reader-v2-labels"
    # reader-v3's "<ROOT>/..." label folder -> the same labels here
    return {
        "data/ink9um/labels/aligned-scrollprizeorg-21slices": team / "aligned-scrollprizeorg-21slices",
        "data/ink9um/labels/native9-scrollprizeorg-21slices": team / "native9-scrollprizeorg-21slices",
        "data/pseudo/aligned-scrollprizeorg-21slices":
            DATA / "labels" / "ink9um-dense-pseudolabels" / "pseudo_labels" / "aligned-scrollprizeorg-21slices",
        "data/p009b/labels": dense / "0009B",
        **{f"data/v2/{scroll}/labels": dense / scroll for scroll in ("0139", "0814", "0500P2", "0343P", "0172")},
    }


def volume_sources() -> dict[tuple[str, str], str]:
    """(label folder name, segment) -> the public surface volume the labels sit on (key in the open-data bucket)."""
    team = json.loads((HERE / "ink_9um_volumes.json").read_text())  # the table in the team's ink_9um README
    sources = {(folder, segment): key for folder, segments in team.items() for segment, key in segments.items()}
    with (DATA / "downloads" / "reader-v2-labels" / "manifest.csv").open() as stream:
        for row in csv.DictReader(stream):
            sources[(row["object"], row["segment"])] = row["surface_volume_s3"]
    return sources


def dataset_config(config_path: Path):
    """villa's data settings for a training config, as its trainer derives them."""
    authored = json.loads(config_path.read_text())
    return training_dataset_config(TrainingConfig.from_mapping(resolve_training_mapping(authored)))


def segment_patches(job: tuple[Path, int]):
    """villa's patch discovery for one segment: its (training, validation) patches."""
    config_path, index = job
    config = dataset_config(config_path)
    reader = InkDataset(config, do_augmentations=False, patches=[], segments=[])  # only for its volume opener
    return find_segment_patches(gather_segments(config)[index], reader._open)


def find_patches(config_path: Path) -> None:
    """Find the training patches of every segment and save them as villa's patch cache.

    villa's trainer does this itself on its first run, one segment after the other, which takes over an hour for
    this set. Here the same villa function runs on all cores, and the trainer finds the cache it would have written."""
    config = dataset_config(config_path)
    cache = patch_cache_path(config)
    if cache.exists():
        return
    segments = gather_segments(config)
    print(f"finding patches in {len(segments)} segments ...", flush=True)
    training, validation = [], []
    with ProcessPoolExecutor() as pool:
        jobs = [(config_path, index) for index in range(len(segments))]
        for done, (found_training, found_validation) in enumerate(pool.map(segment_patches, jobs), 1):
            # The workers' patches point at their own copies of the segments; the cache wants this process's.
            training += [replace(patch, segment=segments[done - 1]) for patch in found_training]
            validation += [replace(patch, segment=segments[done - 1]) for patch in found_validation]
            print(f"\rsegments: {done}/{len(segments)}", end="", flush=True)
    save_patch_cache(cache, training + validation)
    print(f"\n{len(training)} training patches -> {cache}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-9um", action="store_true", help="do not build the 24 pooled 9.6 um volumes")
    ap.add_argument("--jobs", type=int, default=2, help="9.6 um volumes built at the same time")
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    reader_v3 = DATA / "reader-v3_train_config.json"
    if not reader_v3.exists():
        urllib.request.urlretrieve(READER_V3_CONFIG, reader_v3)
    config = json.loads(reader_v3.read_text())
    label_folders = fetch_labels(config)
    sources = volume_sources()

    to_build: dict[Path, str] = {}  # pooled 9.6 um volume here -> its 2.4 um source
    for dataset in config["datasets"]:
        original = dataset["segments_path"].removeprefix("<ROOT>/")
        labels = label_folders[original]
        dataset["segments_path"] = str(labels)
        for segment in dataset["segments"]:
            if not (labels / segment).is_dir():
                raise SystemExit(f"labels of {segment} are missing in {labels}")
            if dataset["source_family"] == "public_2p4_level2_zmean4":  # 2.4 um render pooled to ~9.6 um
                volume = DATA / "volumes" / f"{segment}_9um.zarr"
                to_build[volume] = S3 + sources[("aligned-scrollprizeorg-21slices", segment)]
                dataset["surface_volume_paths"][segment] = str(volume)
            else:  # a native 8-9 um render: read it straight from the bucket
                dataset["surface_volume_paths"][segment] = S3 + sources[(labels.name, segment)]

    config["out_dir"] = str(DATA / "runs" / "reader-v3")
    config["patch_cache_filename"] = str(DATA / "patches_384.json")
    config["volume_cache_dir"] = str(DATA / "volume-cache")  # chunks of the streamed volumes
    config["volume_cache_max_gb"] = 0.2  # per volume: at most 15 GB for the 75 streamed ones
    config["checkpoint"] = None  # finetune.py sets the reader-v3 checkpoint
    (DATA / "train_config.json").write_text(json.dumps(config, indent=1))
    segments = sum(len(dataset["segments"]) for dataset in config["datasets"])
    print(f"wrote data/train_config.json: {segments} segments in {len(config['datasets'])} dataset groups")

    missing = {volume: source for volume, source in to_build.items() if not volume.exists()}
    print(f"pooled 9.6 um volumes: {len(to_build) - len(missing)}/{len(to_build)} built")
    if args.no_9um:
        return
    (DATA / "volumes").mkdir(exist_ok=True)
    if missing:
        print(f"building {len(missing)} pooled 9.6 um volumes with villa's prepare_9um_isotropic_input")

    def build(item):
        volume, source = item
        for attempt in range(8):  # the bucket drops connections now and then; villa's tool then starts over
            shutil.rmtree(volume.with_name(volume.name + ".partial"), ignore_errors=True)
            try:
                prepare_isotropic_input(source, volume, level="2", workers=8)
                return volume.name
            except Exception as error:  # noqa: BLE001
                print(f"{volume.name}: {error!r}, trying again", flush=True)
        raise SystemExit(f"could not build {volume.name}")

    with ThreadPoolExecutor(args.jobs) as pool:
        for done, name in enumerate(pool.map(build, missing.items()), 1):
            print(f"[{done}/{len(missing)}] {name}", flush=True)
    find_patches(DATA / "train_config.json")


if __name__ == "__main__":
    main()
