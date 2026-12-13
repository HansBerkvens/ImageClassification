# ImageClassification

Classifies photos of Dutch property listings into seven image types with a fine-tuned ResNet-50. Floor plans are the priority class. The second step would be to apply a clustering algorithm per listing to attempt to group photos of the same room, but that is an untested draft for now.

## Pipeline

1. - `labeling.py` downloads the photos listed in `image_urls.csv`
   - turns each into a 3x224x224 tensor
   - saves it as `images/<listing_id>/<hash>.pt`
   - opens a tkinter window where you label each photo
   - every label appends a row to `image_labels.csv`
2. - `train.py` splits the labelled photos by listing into train, val and test sets 
   - trains an ImageNet-pretrained ResNet-50 in a number of epochs
   - keeps the checkpoint with the best val macro-F1
   - scores that checkpoint once on test. 
   - `predict.py` classifies every photo of one or more listings from the command line, with `predict_listing` from `model.py`; its browse functions show predictions and mistakes.
3. - `room_clusterer.py` turns the trained network into a feature extractor 
   - clusters the `interior_other` photos of one listing
   - flags the photo closest to each cluster centre as that room's representative

## Code structure

Each file imports only from files on a lower level:

| level | file | holds |
|---|---|---|
| 0 | `image_config.py` | classes, labelling keys, label mappings, paths from the repo root |
| 0 | `util.py` | logging setup |
| 1 | `image_tensors.py` | photo tensors on disk, the label file, showing a tensor in tkinter |
| 2 | `model.py` | the ResNet-50, loading the checkpoint, `predict_listing` |
| 3 | `labeling.py`, `train.py`, `predict.py`, `room_clusterer.py` | the scripts you run |

## Where to start

Read the main block at the bottom of `train.py`. It runs the whole training flow: `load_labels` (from `image_tensors.py`), `split_labels`, `build_loaders`, `build_model` (from `model.py`) and `train`, then `evaluate` on the test set.

## Data

The data stays out of the repo (see `.gitignore`). I collected the photo URLs from public listing pages of a Dutch property portal with a Selenium script, which this repo leaves out. Besides one folder per listing, `images/` holds loose example photos grouped by type in the folders `balcony`, `banner`, `garden` and `house`.

Expected layout:

```
images/<listing_id>/<hash>.pt     3x224x224 tensors with values in [0, 1]
image_labels.csv                  url, image_label, listing_id, hash
image_urls.csv                    url, listing_id (input for labeling.py)
models/image_type_classifier.pth  trained weights
logs/                             one log file per run
```

## Model and training

- ResNet-50 with ImageNet weights (`IMAGENET1K_V2`). Only the last residual block (`layer4`) and a new 7-class output layer (`fc`) train; the rest stays frozen.
- Inputs get the ImageNet normalization the pretrained weights expect.
- Adam with two learning rates: a lower one for `layer4`, so the pretrained block adapts without losing its ImageNet features, and a higher one for the new `fc`.
- A `WeightedRandomSampler` gives each class roughly equal weight in the training batches. Macro-F1 picks the checkpoint, so the small classes count as much as `interior_other`.
- The split uses `StratifiedGroupKFold`: all photos of a listing land in one set. This is to prevent skewed results that is caused by 2 very similar images of the same property landing on different sides, with 1 in training and 1 in validation.

Batch size, learning rates, number of epochs and the split settings are constants in `# SECTION globals` of `train.py`. Each training run writes its split, scores and confusion matrices to `logs/`.

## Reference run

Run of 10 December 2026, with the code at commit `8138cfa`, `RANDOM_STATE = 23` and an RTX 3070 Laptop GPU. A run on other data or settings gives other numbers.

### Data

5,022 labelled photos (5,081 rows in `image_labels.csv` minus 59 duplicate URLs): 4,822 from 128 listings and 200 loose example photos.

| class | labelled photos |
|---|---:|
| `interior_other` | 2,524 |
| `exterior_house_garden` | 634 |
| `exterior_other` | 612 |
| `other_map` (floor plans) | 522 |
| `interior_bathroom` | 368 |
| `exterior_balcony` | 288 |
| `other_banner` | 74 |
| **total** | **5,022** |

### Split

| set | photos | listings | loose photos |
|---|---:|---:|---:|
| train | 3,269 | 84 | 142 |
| val | 785 | 20 | 30 |
| test | 968 | 24 | 28 |

Every class stays within 1.8 percentage points of its overall share in each set.

### Training

Val macro-F1 peaked at 0.938 in epoch 10 of 30. That checkpoint is the saved model.

### Test set

The test set played no part in training or in choosing the checkpoint.

| metric | score |
|---|---:|
| macro-F1 | 0.939 |
| macro precision | 0.951 |
| macro recall | 0.931 |
| accuracy | 0.950 (920 of 968) |


Confusion matrix, rows are the true class, columns the prediction:

| true \ predicted | interior_other | interior_bathroom | exterior_other | exterior_house_garden | exterior_balcony | other_map | other_banner |
|---|---:|---:|---:|---:|---:|---:|---:|
| interior_other | 466 | 2 | 1 | 0 | 0 | 0 | 0 |
| interior_bathroom | 4 | 71 | 0 | 0 | 0 | 0 | 0 |
| exterior_other | 1 | 0 | 100 | 22 | 1 | 0 | 0 |
| exterior_house_garden | 1 | 0 | 6 | 120 | 0 | 0 | 0 |
| exterior_balcony | 2 | 0 | 5 | 3 | 48 | 0 | 0 |
| other_map | 0 | 0 | 0 | 0 | 0 | 100 | 0 |
| other_banner | 0 | 0 | 0 | 0 | 0 | 0 | 15 |

The model scores 100% in both precision and recall for `other_map`, the main column of interest. Most mistakes sit between `exterior_other` and `exterior_house_garden`, partly because they were difficult to label at times. At what point is it a picture of the front of the house and at what point is it a picture of the street itself?

## Setup

Python 3.14. Install PyTorch with CUDA first, then the rest:

```
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Without a GPU, skip the third line; `requirements.txt` then installs the CPU build.

## Running

Paths start from the repo root, so the scripts run from any folder. Each main block calls `set_logging`, which writes to the console and to `logs/`.

```
python labeling.py               # download and label the photos in image_urls.csv
python train.py                  # split, train, evaluate on test
python predict.py --listing 44408796 80850938 --browse  # classify listings, optionally browse the results
python room_clusterer.py         # cluster the interior photos of EXAMPLE_LISTING_ID
```

Without `--listing`, `predict.py` uses `LISTING_IDS` at the top of the file. In an interactive console, call `set_logging("console")` from `util` first; without it the INFO messages stay hidden.

## Limitations

- There are no tests yet. The first ones I would write: `load_labels` drops rows without a tensor on disk, every label in `image_labels.csv` exists in `LABEL_MAP`, and `split_labels` never puts one listing in two sets.
- The classes are imbalanced: the reference run has 2,524 `interior_other` photos against 74 `other_banner`. The weighted sampler and macro-F1 handle this; more banner photos would help more.
- The model overfits. In the reference run, val macro-F1 peaks in epoch 10 and drifts down while the training loss approaches zero. There is no early stopping or data augmentation yet.
- `requires_grad = False` freezes the weights of the early layers, but in training mode their BatchNorm layers still update their running mean and variance.
- `CenterCrop(224)` cuts off the outer edges of wide images such as floor plans.
- The reference run used 128 listings, a small set. Its test set holds 24 of them, plus 28 loose photos.
- `predict_listing` sends one photo at a time through the model, with listings in parallel threads. Batches through a `DataLoader` would be faster.
- The tkinter windows are development tools for labelling and checking, not production code.
- Room clustering is a draft. On listing `44408796` it found 2 clusters for 25 interior photos, not one cluster per room.
