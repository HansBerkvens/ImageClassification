import logging
import tkinter as tk

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageTk
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from image_type_classifier import DEVICE, DISPLAY_SIZE, IMAGES_DIR, NORMALIZE, load_model, predict_listing
from util import set_logging

# SECTION globals
INTERIOR_LABEL = "interior_other"
MIN_CLUSTERS = 2
MAX_CLUSTERS = 15
EXAMPLE_LISTING_ID = "44408796"
logger = logging.getLogger("room_clusterer")


# SECTION embeddings
def extract_interior_embeddings(listing_id: str, df_preds: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Extract 2048-dim ResNet-50 embeddings for the photos of a listing predicted as INTERIOR_LABEL.

    Loads the trained classifier and replaces its fc layer with Identity, so the model returns
    the pooled backbone features instead of class scores.

    Args:
        listing_id: Listing folder name under IMAGES_DIR.
        df_preds: Predictions DataFrame as returned by predict_listing().

    Returns:
        Tuple of (hashes, embeddings) where embeddings has shape (N, 2048).
    """
    df_interior = df_preds[df_preds["predicted_label"] == INTERIOR_LABEL].reset_index(drop=True)
    logger.info(f"Photos predicted as {INTERIOR_LABEL} in listing {listing_id}: {len(df_interior)} of {len(df_preds)}")

    backbone = load_model()
    backbone.fc = nn.Identity()

    hashes = []
    embeddings = []

    with torch.no_grad():
        for image_hash in df_interior["hash"]:
            tensor = torch.load(f"{IMAGES_DIR}/{listing_id}/{image_hash}.pt", weights_only=True)
            embedding = backbone(NORMALIZE(tensor).unsqueeze(0).to(DEVICE)).squeeze(0).cpu().numpy()
            hashes.append(image_hash)
            embeddings.append(embedding)

    return hashes, np.array(embeddings)


# SECTION clustering
def find_optimal_k(embeddings: np.ndarray) -> int:
    """Find the optimal number of room clusters using silhouette score.

    Sweeps K from MIN_CLUSTERS to min(N//2, MAX_CLUSTERS) and returns the K
    that maximises the silhouette score. Returns MIN_CLUSTERS when the image
    count is too low to sweep.

    Args:
        embeddings: Array of shape (N, 2048) containing image embeddings, with N >= 2.

    Returns:
        Optimal number of clusters K.
    """
    n = len(embeddings)
    max_k = min(n // 2, MAX_CLUSTERS)

    if max_k < MIN_CLUSTERS:
        return MIN_CLUSTERS

    best_k, best_score = MIN_CLUSTERS, -1.0

    for k in range(MIN_CLUSTERS, max_k + 1):
        labels = AgglomerativeClustering(n_clusters=k).fit_predict(embeddings)
        score = silhouette_score(embeddings, labels)
        if score > best_score:
            best_score = score
            best_k = k

    return best_k


def cluster_rooms(hashes: list[str], embeddings: np.ndarray, k: int) -> pd.DataFrame:
    """Cluster images into k rooms and select one representative per cluster.

    The representative is the image whose embedding is closest to the cluster
    centroid by Euclidean distance.

    Args:
        hashes: List of image hash strings matching the rows of embeddings.
        embeddings: Array of shape (N, 2048) containing image embeddings.
        k: Number of clusters.

    Returns:
        DataFrame with columns hash, cluster, is_representative.
    """
    labels = AgglomerativeClustering(n_clusters=k).fit_predict(embeddings)
    df_clusters = pd.DataFrame({"hash": hashes, "cluster": labels, "is_representative": False})

    for cluster_id in range(k):
        mask = labels == cluster_id
        centroid = embeddings[mask].mean(axis=0)
        distances = np.linalg.norm(embeddings[mask] - centroid, axis=1)
        representative_idx = np.where(mask)[0][distances.argmin()]
        df_clusters.iloc[representative_idx, df_clusters.columns.get_loc("is_representative")] = True

    return df_clusters


# SECTION inference
def get_room_representatives(listing_id: str) -> pd.DataFrame:
    """Run the full clustering pipeline for a listing.

    Classifies all images in the listing, keeps the INTERIOR_LABEL photos, extracts embeddings,
    finds the optimal number of room clusters, and returns cluster assignments with one
    representative flagged per room. With fewer than 2 interior photos there is nothing to
    cluster, so each photo becomes its own room.

    Args:
        listing_id: Listing subfolder name under IMAGES_DIR.

    Returns:
        DataFrame with columns hash, cluster, is_representative.
    """
    df_preds = predict_listing(listing_id)
    hashes, embeddings = extract_interior_embeddings(listing_id, df_preds)
    if len(hashes) < 2:
        return pd.DataFrame({"hash": hashes, "cluster": range(len(hashes)), "is_representative": True})

    k = find_optimal_k(embeddings)
    logger.info(f"Optimal clusters for listing {listing_id}: {k}")
    return cluster_rooms(hashes, embeddings, k)


def browse_clusters(listing_id: str, df_clusters: pd.DataFrame) -> None:
    """Show every clustered photo of a listing in a tkinter window, grouped by cluster.

    Within a cluster the representative comes first.

    Args:
        listing_id: Listing subfolder name under IMAGES_DIR.
        df_clusters: Cluster assignments as returned by get_room_representatives().
    """
    df_sorted = df_clusters.sort_values(["cluster", "is_representative"], ascending=[True, False]).reset_index(drop=True)
    current = [0]

    root = tk.Tk()
    root.title(f"Room clusters — {listing_id}")

    img_label = tk.Label(root)
    img_label.pack()

    info_var = tk.StringVar()
    tk.Label(root, textvariable=info_var, font=("Arial", 14, "bold")).pack(pady=5)

    progress_var = tk.StringVar()
    tk.Label(root, textvariable=progress_var, font=("Arial", 10)).pack()

    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=10)

    def show_current():
        if current[0] >= len(df_sorted):
            root.destroy()
            return
        row = df_sorted.iloc[current[0]]
        cluster_size = int((df_clusters["cluster"] == row["cluster"]).sum())
        tensor = torch.load(f"{IMAGES_DIR}/{listing_id}/{row['hash']}.pt", weights_only=True)
        arr = (tensor.permute(1, 2, 0).numpy() * 255).astype("uint8")
        photo = ImageTk.PhotoImage(Image.fromarray(arr).resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.LANCZOS))
        img_label.config(image=photo)
        img_label.image = photo
        representative = ", representative" if row["is_representative"] else ""
        info_var.set(f"Room {int(row['cluster']) + 1}  ({cluster_size} image{'s' if cluster_size != 1 else ''}{representative})")
        progress_var.set(f"{current[0] + 1} / {len(df_sorted)} images ({row['hash']})")

    def advance(_=None):
        current[0] += 1
        show_current()

    tk.Button(btn_frame, text="Next (n / →)", width=15, command=advance).pack()
    root.bind("n", advance)
    root.bind("<Right>", advance)

    show_current()
    root.mainloop()


# SECTION main
if __name__ == "__main__":
    log_file = set_logging("room_clusterer")
    logger.info(f"Clustering listing {EXAMPLE_LISTING_ID}, logging to {log_file}")
    df_clusters = get_room_representatives(EXAMPLE_LISTING_ID)
    logger.info(f"Cluster assignments:\n{df_clusters.to_string()}")
    browse_clusters(EXAMPLE_LISTING_ID, df_clusters)
