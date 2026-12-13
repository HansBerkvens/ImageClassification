import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms

from image_config import LABEL_MAP_INV, NUM_CLASSES, ROOT_DIR
from image_tensors import list_image_hashes, load_image_tensor

MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "image_type_classifier.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# The saved tensors hold pixel values in [0, 1]; the pretrained ResNet-50 expects ImageNet statistics.
NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
logger = logging.getLogger("model")


# SECTION model
def build_model() -> nn.Module:
    """Build an ImageNet-pretrained ResNet-50 with a NUM_CLASSES output layer.

    All weights are frozen except the last residual block (layer4) and the new final
    linear layer (fc); those two are what training updates.

    Returns:
        Model moved to DEVICE.
    """
    model = models.resnet50(weights="IMAGENET1K_V2")
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)


def load_model() -> nn.Module:
    """Load the saved model checkpoint from MODEL_PATH.

    Returns:
        Model in eval mode on DEVICE.
    """
    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    return model


# SECTION inference
def predict_listing(listing_ids: str | int | list[str | int], model: nn.Module | None = None) -> pd.DataFrame:
    """Classify every saved tensor of one or more listings.

    Listings run in parallel threads; within a listing the photos go through the model one at a time.

    Args:
        listing_ids: One listing ID or a list of them, each with a folder under IMAGES_DIR.
        model: Model to predict with. Loaded from MODEL_PATH when None.

    Returns:
        DataFrame with one row per photo and columns listing_id, hash, predicted_label, confidence.
    """
    if model is None:
        model = load_model()
    if not isinstance(listing_ids, list):
        listing_ids = [listing_ids]

    n = len(listing_ids)
    logger.info(f"Starting predictions for {n} listing(s)")
    completed = [0]
    lock = threading.Lock()

    def predict_one(lid):
        current_rows = []

        with torch.no_grad():
            for image_hash in list_image_hashes(lid):
                tensor = load_image_tensor(lid, image_hash)
                probs = torch.softmax(model(NORMALIZE(tensor).unsqueeze(0).to(DEVICE)), dim=1).squeeze(0)
                pred_idx = int(probs.argmax().item())
                current_rows.append({
                    "listing_id": lid,
                    "hash": image_hash,
                    "predicted_label": LABEL_MAP_INV[pred_idx],
                    "confidence": round(probs[pred_idx].item(), 4),
                })

        with lock:
            completed[0] += 1
            logger.info(f"({completed[0]}/{n}) Completed listing {lid}")

        return current_rows

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(predict_one, lid) for lid in listing_ids]

    result = [row for f in futures for row in f.result()]
    return pd.DataFrame(result)
