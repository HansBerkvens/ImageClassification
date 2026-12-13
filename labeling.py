import io
import logging
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import torch
from PIL import Image
from torchvision import transforms

from image_config import IMAGE_CLASSES, LABELS_CSV, ROOT_DIR, SKIP_KEY
from image_tensors import save_tensor, tensor_to_photo, url_to_hash
from util import set_logging

# SECTION globals
URLS_CSV = ROOT_DIR / "image_urls.csv"  # photos to download, with columns url and listing_id
MAX_WORKERS = 10
session = requests.Session()
logger = logging.getLogger("labeling")

# Standard ImageNet preprocessing: scale the short edge to 256 px, then cut out the centre 224x224.
# The crop drops the outer edges of wide images such as floor plans. ToTensor scales pixels to
# [0, 1]; the classifier applies the ImageNet normalization when it loads the tensors.
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


# SECTION download
def read_image_urls() -> dict[str, str]:
    """Read the photos to download from URLS_CSV, dropping rows without a url or listing_id.

    Returns:
        Dict mapping each photo URL to its listing_id.
    """
    df_urls = pd.read_csv(URLS_CSV, dtype={"url": str, "listing_id": str})
    logger.info(f"URLs read: {df_urls.shape}, unique url: {df_urls['url'].nunique()}, NaN url or listing_id: {df_urls[['url', 'listing_id']].isna().any(axis=1).sum()}")
    df_urls = df_urls.dropna(subset=["url", "listing_id"]).drop_duplicates(subset="url")
    logger.info(f"After dropping NaN and duplicate urls: {df_urls.shape}, unique listing_id: {df_urls['listing_id'].nunique()}")
    return dict(zip(df_urls["url"], df_urls["listing_id"]))


def fetch_and_transform(image_url: str) -> torch.Tensor:
    """Download one photo and turn it into a (3, 224, 224) tensor with values in [0, 1].

    Args:
        image_url: URL of the photo.

    Returns:
        The transformed photo.
    """
    with session.get(image_url, timeout=10) as response:
        response.raise_for_status()
        content = response.content
    image = Image.open(io.BytesIO(content)).convert("RGB")
    return TRANSFORM(image)


def fetch_and_transform_batch(image_urls: list[str], max_workers: int = MAX_WORKERS) -> dict[str, torch.Tensor | None]:
    """Download and transform photos in parallel threads.

    Args:
        image_urls: URLs of the photos.
        max_workers: Number of downloads running at the same time.

    Returns:
        Dict mapping each URL to its tensor, or to None when the download or transform failed.
    """
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_url = {executor.submit(fetch_and_transform, url): url for url in image_urls}
        for future in as_completed(future_to_url):
            url = future_to_url[future]
            try:
                results[url] = future.result()
            except Exception as e:
                logger.warning(f"Failed {url}: {e}")
                results[url] = None
    n_failed = sum(tensor is None for tensor in results.values())
    logger.info(f"Downloaded {len(results) - n_failed} of {len(results)} photos, {n_failed} failed")
    return results


# SECTION storage
def save_batch(url_to_tensor: dict[str, torch.Tensor | None], url_to_listing: dict[str, str]) -> None:
    """Save all non-None tensors in url_to_tensor to disk under their listing subfolder.

    Args:
        url_to_tensor: Dict mapping a photo URL to its tensor, or to None for failed downloads.
        url_to_listing: Dict mapping each URL to its listing_id.
    """
    for url, tensor in url_to_tensor.items():
        if tensor is not None:
            save_tensor(tensor, url, url_to_listing[url])


# SECTION labeling
def label_images(url_to_tensor: dict[str, torch.Tensor | None], url_to_listing: dict[str, str]) -> None:
    """Show each downloaded photo in a tkinter window and append the chosen label to LABELS_CSV.

    There is one button and one key per class in IMAGE_CLASSES; the second value of each class
    sets the button's row. SKIP_KEY moves on without a label. Each label appends a row with
    url, image_label, listing_id and hash. Entries whose tensor is None (failed downloads) are
    left out. The classifier only trains on labels whose tensor is on disk, so run save_batch() first.

    Args:
        url_to_tensor: Dict mapping a photo URL to its tensor, or to None for failed downloads.
        url_to_listing: Dict mapping each URL to its listing_id.
    """
    urls = [url for url, tensor in url_to_tensor.items() if tensor is not None]
    current = [0]

    root = tk.Tk()
    root.title("Image Labeller")

    img_label = tk.Label(root)
    img_label.pack()

    progress_var = tk.StringVar()
    tk.Label(root, textvariable=progress_var, font=("Arial", 12)).pack(pady=5)

    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=10)

    def show_current():
        if current[0] >= len(urls):
            root.destroy()
            return
        photo = tensor_to_photo(url_to_tensor[urls[current[0]]])
        img_label.config(image=photo)
        img_label.image = photo
        progress_var.set(f"{current[0] + 1} / {len(urls)}")

    def advance():
        current[0] += 1
        show_current()

    def save_and_advance(image_label: str):
        url = urls[current[0]]
        listing_id = url_to_listing[url]
        pd.DataFrame({"url": [url], "image_label": [image_label], "listing_id": [listing_id], "hash": [url_to_hash(url)]}).to_csv(
            LABELS_CSV, index=False, mode="a", header=not LABELS_CSV.exists()
        )
        advance()

    col_counter = {}
    for label, (key, row) in IMAGE_CLASSES.items():
        col = col_counter.get(row, 0)
        col_counter[row] = col + 1
        tk.Button(btn_frame, text=f"{label.capitalize()} ({key})", width=15,
                  command=lambda l=label: save_and_advance(l)).grid(row=row, column=col, padx=5, pady=3)
        root.bind(key, lambda _, l=label: save_and_advance(l))

    # The skip button goes on the row below the class buttons
    skip_row = max(r for _, r in IMAGE_CLASSES.values()) + 1
    tk.Button(btn_frame, text=f"Skip ({SKIP_KEY})", width=15, command=advance).grid(row=skip_row, column=0, padx=5, pady=3)
    root.bind(SKIP_KEY, lambda _: advance())

    show_current()
    root.mainloop()


# SECTION main
if __name__ == "__main__":
    log_file = set_logging("labeling")
    logger.info(f"Labeling photos from {URLS_CSV}, logging to {log_file}")
    url_to_listing = read_image_urls()
    url_to_tensor = fetch_and_transform_batch(list(url_to_listing))
    save_batch(url_to_tensor, url_to_listing)
    label_images(url_to_tensor, url_to_listing)
