from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
LABELS_CSV = ROOT_DIR / "image_labels.csv"  # one row per labelled photo: url, image_label, listing_id, hash

# class name: (labelling key, button row in the labelling window).
# The order sets the model's output index, so reordering or adding classes requires retraining.
IMAGE_CLASSES = {
    "interior_other": ("i", 0),
    "interior_bathroom": ("p", 0),

    "exterior_other": ("e", 1),
    "exterior_house_garden": ("h", 1),
    "exterior_balcony": ("b", 1),

    "other_map": ("m", 2),
    "other_banner": ("z", 2),
}
SKIP_KEY = "s"

NUM_CLASSES = len(IMAGE_CLASSES)
LABEL_MAP = {label: idx for idx, label in enumerate(IMAGE_CLASSES)}
LABEL_MAP_INV = {idx: label for label, idx in LABEL_MAP.items()}
