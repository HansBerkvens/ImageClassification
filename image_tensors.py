import hashlib
import logging
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageTk

from image_config import LABEL_MAP, LABELS_CSV, ROOT_DIR

IMAGES_DIR = ROOT_DIR / "images"
DISPLAY_SIZE = 672  # width and height in pixels of a photo in the tkinter windows
logger = logging.getLogger("image_tensors")


# SECTION tensors on disk
def url_to_hash(url: str) -> str:
    """Return the first 10 hex characters of the URL's MD5 hash, used as the photo's file name and id.

    Args:
        url: URL of the photo.

    Returns:
        10-character hash.
    """
    return hashlib.md5(url.encode()).hexdigest()[:10]


def tensor_path(listing_id: str, image_hash: str) -> Path:
    """Return the path of a photo's tensor: IMAGES_DIR/<listing_id>/<image_hash>.pt.

    Args:
        listing_id: Listing the photo belongs to; names the subfolder.
        image_hash: Hash of the photo's URL, as returned by url_to_hash().

    Returns:
        Path of the .pt file.
    """
    return IMAGES_DIR / str(listing_id) / f"{image_hash}.pt"


def list_image_hashes(listing_id: str) -> list[str]:
    """Return the hashes of all saved tensors of a listing, sorted.

    Args:
        listing_id: Listing folder name under IMAGES_DIR.

    Returns:
        Hash of each .pt file in the listing's folder.

    Raises:
        FileNotFoundError: If the listing has no folder under IMAGES_DIR.
    """
    folder = IMAGES_DIR / str(listing_id)
    if not folder.is_dir():
        raise FileNotFoundError(f"No image folder for listing {listing_id}: {folder}")
    return sorted(path.stem for path in folder.glob("*.pt"))


def save_tensor(tensor: torch.Tensor, url: str, listing_id: str) -> None:
    """Save a photo's tensor under its listing folder, named after the hash of its URL.

    Args:
        tensor: Photo as a (3, 224, 224) tensor with values in [0, 1].
        url: URL of the photo, hashed into the file name.
        listing_id: Listing the photo belongs to; names the subfolder.
    """
    path = tensor_path(listing_id, url_to_hash(url))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, path)


def load_image_tensor(listing_id: str, image_hash: str) -> torch.Tensor:
    """Load a photo's saved tensor.

    Args:
        listing_id: Listing the photo belongs to.
        image_hash: Hash of the photo's URL.

    Returns:
        Photo as a (3, 224, 224) tensor with values in [0, 1].
    """
    return torch.load(tensor_path(listing_id, image_hash), weights_only=True)


# SECTION labels
def load_labels() -> pd.DataFrame:
    """Read and clean LABELS_CSV.

    Deduplicates on URL, drops rows whose tensor file does not exist on disk,
    and maps string image_label values to integer class indices via LABEL_MAP.

    Returns:
        DataFrame with columns url, image_label, listing_id, hash, label (int).
    """
    df = pd.read_csv(LABELS_CSV, dtype={"hash": str, "listing_id": str})
    logger.info(f"Labels read: {df.shape}, unique url: {df['url'].nunique()}, unique listing_id: {df['listing_id'].nunique()}")
    df = df.drop_duplicates(subset="url")
    df = df[df.apply(
        lambda row: tensor_path(row['listing_id'], row['hash']).exists(),
        axis=1,
    )].copy()
    logger.info(f"After dedupe and tensor check: {df.shape}, unique listing_id: {df['listing_id'].nunique()}")
    df["label"] = df["image_label"].map(LABEL_MAP).astype(int)
    return df.reset_index(drop=True)


# SECTION display
def tensor_to_photo(tensor: torch.Tensor) -> ImageTk.PhotoImage:
    """Turn a photo tensor into a DISPLAY_SIZE x DISPLAY_SIZE image for a tkinter widget.

    A tkinter root window must exist before calling this.

    Args:
        tensor: Photo as a (3, H, W) tensor with values in [0, 1].

    Returns:
        Image to pass to a tkinter Label.
    """
    arr = (tensor.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return ImageTk.PhotoImage(Image.fromarray(arr).resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.LANCZOS))
