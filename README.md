# Depth-reversed finetuning

Proof of Concept: finetune an ink model on free "no ink" examples made by using the back of the papyrus.

The importance of proper no-ink labels is underestimated. Ideally the space between letter-strokes is used for this, but this only works if you are pretty confident about your ink labels. Margins can contain ink too, and on a prize scroll you often can't even locate them without proper segmentation. That leaves us with the reverse of the papyrus.

The reverse is the very same piece of papyrus, seen from the other side. It has similar fibers, glue, contamination, pinholes, carbonisation and deformations as the written side, only without the ink facing the reader. That makes it a good negative: whatever the model still calls ink there is noise. Just make sure to rotate the backsides 90 degrees, otherwise the model learns that vertical fibers mean no-ink (assuming correct sheet-centering).

Initial experiments show you can tune this concept pretty well, from a slight noise reduction, to practical removal (at the expense of losing faint ink). I use it in basically all my finetunes now.

I introduce this concept with two small finetunes, further explained below. Results on held-out first letter prize segments show noise reduction with minimal loss of letter clarity. An extreme example, where I pushed this concept much further, is also included for illustration.

This approach can be improved by properly snapping the depth reverse to the surface of the verso. For now we (incorrectly) assume the last depth window is also the surface of the reverse. Innaccurate segmentation worsens potential effects of this assumption. It's likely that in certain cases of bad segmentation we for example train out ink of touching neighbours.

**PHerc0343** (Erwin Nieuwlaar)
![PHerc0343](figures/PHerc0343_1.jpg)

## The concept

Ink models such as [reader-v3](https://github.com/DomRusso2/reader-v3) read a *surface volume*: a stack of 17 CT
layers along the normal of a traced papyrus sheet. The ink lies on one face of the sheet, so the order of the
layers matters. Read the same stack in reverse order and you look at the sheet from the other side, where there is
nothing to read.

That gives a negative example for every patch in the training set, at no labelling cost:

1. take the raw crop of a training patch (17 × 384 × 384);
2. reverse its layers and turn it 90° in the sheet: the **backside**;
3. label every pixel of it "no ink".

The 90° turn matters. A papyrus sheet is two layers of fibers at right angles, so the layer nearest the reader
runs one way on the written face and the other way on the back. Without the turn the model could learn the
shortcut "vertical fibers on top: no ink, horizontal fibers on top: ink". Turned 90°, a backside has its fibers
running like a front's, and only the depth order tells the two apart.

A model that calls ink on a backside is reacting to something in the papyrus that is not ink seen from the
written face: fibre patterns, cracks, or the shape of a letter regardless of depth. Finetuning on backsides
penalises exactly that. The check is simple: run the model on a segment with the layers forward and in reverse.
The reverse read should be empty.

## Two finetunes

Both start from reader-v3 and train on reader-v3's own training set (99 segments of 8 scrolls) with reader-v3's
own settings. Only this differs: 1000 steps, batches of 8 instead of 10 (one patch per scroll), half the learning
rate (0.0015), seed 2023, and some samples of every batch are backsides.

![The batches of the two finetunes](figures/batches.png)

*Illustration with crops of the PHerc0846B prize segment, not training data. Green: a regular training patch with
its ink labels. Orange: a backside, labelled no ink everywhere.*

| | letters in a batch | backsides in a batch | the backsides are of |
|---|---|---|---|
| **[Reader-v3-DR](https://huggingface.co/broekzak/reader-v3-DR)** | 5 | 3 | 3 other patches of the training set |
| **[Reader-v3-DR_SL_5050](https://huggingface.co/broekzak/reader-v3-DR_SL_5050)** | 4 | 4 | those same 4 patches ("same letter", 50/50) |

Both models are on Hugging Face (direct downloads:
[reader-v3-DR.pth](https://huggingface.co/broekzak/reader-v3-DR/resolve/main/reader-v3-DR.pth),
[reader-v3-DR_SL_5050.pth](https://huggingface.co/broekzak/reader-v3-DR_SL_5050/resolve/main/reader-v3-DR_SL_5050.pth)).

DR adds backsides as general negatives. DR_SL_5050 is the extreme: the model sees every letter twice in the same
batch, once to be read and once to be ignored, and the only difference between the two is the depth order.

## Results on the First Letters prize segments

The three models read the six segments of the 2026 First Letters prize winners in `segments/`, layers forward
and in reverse. The number is the share of the papyrus where the
model's raw ink probability is at least 0.5.

| segment | reader-v3 forward | reader-v3 reverse | DR forward | DR reverse | DR_SL_5050 forward | DR_SL_5050 reverse |
|---|---|---|---|---|---|---|
| PHerc0211, lines 1-3 | 11.53 % | 7.25 % | 9.84 % | 1.72 % | 9.62 % | 0.38 % |
| PHerc0211, line 2 | 12.13 % | 7.62 % | 10.71 % | 1.95 % | 10.61 % | 0.42 % |
| PHerc0306B | 4.13 % | 2.16 % | 2.46 % | 0.23 % | 2.32 % | 0.13 % |
| PHerc0343 | 11.56 % | 1.51 % | 7.54 % | 0.32 % | 6.90 % | 0.01 % |
| PHerc0846A | 8.68 % | 3.05 % | 3.48 % | 0.85 % | 0.59 % | 0.00 % |
| PHerc0846B | 9.60 % | 1.34 % | 5.61 % | 0.17 % | 2.91 % | 0.00 % |

What this shows:

- **The reverse read empties.** reader-v3 calls ink on 1.3 to 7.6 % of a reversed segment. DR brings that to
  0.2 to 2 %, DR_SL_5050 to 0.4 % or less.
- **The forward read gets more conservative too.** Both finetunes call less ink in the normal direction, and
  DR_SL_5050 much less on PHerc0846A (0.59 %) and PHerc0846B (2.91 %). In the images the clearest strokes
  stay and the speckle between them goes, but faint strokes go with it.
- **The share of ink is not a measure of legibility.** There are no ink labels for these segments, so the table
  cannot say which model reads best. Look at the images.

The images show the forward reads, each normalised: stretched between its minimum and its 99.9th percentile on
the segment (leaving out pixels without a prediction). The percentage in each title is measured on the raw
prediction (probability at least 0.5).

**PHerc0846B** (Brian Koenders)
![PHerc0846B](figures/PHerc0846B_1.jpg)

**PHerc0343** (Erwin Nieuwlaar)
![PHerc0343](figures/PHerc0343_1.jpg)

**PHerc0846A** (Jeff Chen and David Chen)
![PHerc0846A](figures/PHerc0846A_1.jpg)

**PHerc0306B** (Liam Warner and Nicola Bodill)
![PHerc0306B](figures/PHerc0306B_1.jpg)

**PHerc0211, lines 1-3** (Priyank Aranke)
![PHerc0211, lines 1-3](figures/PHerc0211_1.jpg)

**PHerc0211, line 2** (Priyank Aranke)
![PHerc0211, line 2](figures/PHerc0211_2.jpg)

This is a proof of concept: one seed, 1000 steps, six segments, no quantitative evaluation against labels.

### How far it can go

Apply the concept for more rounds and you can train out practically all of the noise, often at the expense of
faint letters, which go with it. Below are two cherry-picked examples, not held out, of how far the effect can
go: reader-v3 on the left, and on the right a model finetuned much more heavily with DR_SL_5050, for about 4000
steps. That model is not one of the two published ones.

![Extreme example 1](figures/extreme_example_1.png)

![Extreme example 2](figures/extreme_example_2.png)

## Run it

Python 3.14 and [uv](https://docs.astral.sh/uv/):

    uv venv --python 3.14 .venv && uv pip install --python .venv -r requirements.txt

Read the prize segments (downloads reader-v3 and the CT it needs):

    python infer.py --direction both                               # reader-v3
    python infer.py --direction both --model reader-v3-DR          # downloaded from Hugging Face
    python infer.py --direction both --model reader-v3-DR_SL_5050
    python make_figures.py                                         # the figures and numbers above

The two finetunes are on Hugging Face, in reader-v3's checkpoint format:
[broekzak/reader-v3-DR](https://huggingface.co/broekzak/reader-v3-DR) and
[broekzak/reader-v3-DR_SL_5050](https://huggingface.co/broekzak/reader-v3-DR_SL_5050). `infer.py` downloads them,
unless you made your own in `models/`.

Finetune yourself:

    python prepare_training_data.py   # reader-v3's training set: labels, 24 volumes built locally (~40 GB)
    python finetune.py DR             # -> models/reader-v3-DR.pth
    python finetune.py DR_SL_5050     # -> models/reader-v3-DR_SL_5050.pth

One finetune takes about 35 minutes on a 12 GB GPU (fp16, 6.5 GB peak). The other 75 volumes are streamed from
the open-data bucket while training; villa caches their chunks under `data/volume-cache`, which can grow by
several GB during a run.

| file | what it does |
|---|---|
| `finetune.py` | The concept: `backside()` and `DepthReversedDataset`, about 50 lines on top of villa's trainer. |
| `prepare_training_data.py` | Gets reader-v3's training set and writes a villa training config for it. |
| `infer.py` | Renders a segment's surface volume and runs villa's ink inference on it. |
| `make_figures.py` | The figures and the table in this README. |
| `segments/` | The prize segments (tifxyz) and `segments.json` with where each came from. |

Loading, geometry, CT reading, training and inference are all [villa](https://github.com/ScrollPrize/villa)'s
`vesuvius` package, imported and pinned in `requirements.txt`.

## Credits

- reader-v3 and its dense labels: Domenico Russo ([reader-v3](https://github.com/DomRusso2/reader-v3)).
- Training labels and scans: the Vesuvius Challenge team's `ink_9um` corpus and open data.
- Segments: the First Letters prize winners named above; `segments/segments.json` links each source repository.
  They remain under their authors' licences.

## Licence

The code is under the [MIT licence](LICENSE). The segments in `segments/` are not: they keep the licences of
their authors' repositories, linked in `segments/segments.json`.
