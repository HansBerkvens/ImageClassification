import logging
import os
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyperclip
import torch
import torch.nn as nn
from PIL import Image, ImageTk
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from image_config import IMAGE_CLASSES
from util import set_logging

# SECTION globals
IMAGES_DIR = "images"
MODELS_DIR = "models"
LABELS_CSV = "image_labels.csv"
MODEL_PATH = os.path.join(MODELS_DIR, "image_type_classifier.pth")
EPOCHS = 30
BATCH_SIZE = 16
LR_HEAD = 1e-3
LR_LAYER4 = 1e-4  # lower than the new head, so the pretrained block adapts without losing its ImageNet features
SPLIT_FOLDS = 5  # 1 of 5 listing folds goes to test, then 1 of 5 of the rest to val: about 64/16/20
RANDOM_STATE = 23
NUM_CLASSES = len(IMAGE_CLASSES)
LABEL_MAP = {label: idx for idx, label in enumerate(IMAGE_CLASSES)}
LABEL_MAP_INV = {idx: label for label, idx in LABEL_MAP.items()}
DISPLAY_SIZE = 672
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# The saved tensors hold pixel values in [0, 1]; the pretrained ResNet-50 expects ImageNet statistics.
NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
logger = logging.getLogger("image_type_classifier")


# SECTION data
class ImageTypeDataset(Dataset):
    """Labelled listing photos, read from their saved tensors and normalized for ResNet-50.

    Args:
        df: Labels DataFrame with columns listing_id, hash and label (int index into LABEL_MAP).
    """

    def __init__(self, df: pd.DataFrame):
        self.records = list(df[["listing_id", "hash", "label"]].itertuples(index=False, name=None))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        listing_id, image_hash, label = self.records[idx]
        tensor = torch.load(f"{IMAGES_DIR}/{listing_id}/{image_hash}.pt", weights_only=True)
        return NORMALIZE(tensor), label


def load_labels() -> pd.DataFrame:
    """Read and clean image_labels.csv.

    Deduplicates on URL, drops rows whose tensor file does not exist on disk,
    and maps string image_label values to integer class indices via LABEL_MAP.

    Returns:
        DataFrame with columns url, image_label, listing_id, hash, label (int).
    """
    df = pd.read_csv(LABELS_CSV, dtype={"hash": str, "listing_id": str})
    logger.info(f"Labels read: {df.shape}, unique url: {df['url'].nunique()}, unique listing_id: {df['listing_id'].nunique()}")
    df = df.drop_duplicates(subset="url")
    df = df[df.apply(
        lambda row: os.path.exists(f"{IMAGES_DIR}/{row['listing_id']}/{row['hash']}.pt"),
        axis=1,
    )].copy()
    logger.info(f"After dedupe and tensor check: {df.shape}, unique listing_id: {df['listing_id'].nunique()}")
    df["label"] = df["image_label"].map(LABEL_MAP).astype(int)
    return df.reset_index(drop=True)


def hold_out_fold(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out one fold of split groups, stratified on label.

    StratifiedGroupKFold keeps all photos with the same split_group in the same fold and assigns
    groups to folds so that each fold's class proportions stay close to those of df.

    Args:
        df: Labels DataFrame with columns split_group and label.

    Returns:
        Tuple of (df_rest, df_fold), where df_fold holds about 1 / SPLIT_FOLDS of the rows.
    """
    splitter = StratifiedGroupKFold(n_splits=SPLIT_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    idx_rest, idx_fold = next(splitter.split(df, y=df["label"], groups=df["split_group"]))
    return df.iloc[idx_rest], df.iloc[idx_fold]


def split_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labelled photos into train, val and test sets by listing, stratified on label.

    All photos of a listing land in the same set, so two photos of the same house never end up
    on both the training and the evaluation side. Folders whose name is not a numeric listing ID
    (balcony, banner, garden, house) hold loose photos from many listings; each of those photos
    forms its own group. One fold goes to test, then one fold of the rest goes to val.

    Args:
        df: Cleaned labels DataFrame as returned by load_labels().

    Returns:
        Tuple of (df_train, df_val, df_test), each with an added split_group column.
    """
    df = df.copy()
    df["split_group"] = df["listing_id"].where(df["listing_id"].str.isdigit(), df["hash"])
    logger.info(f"Before split: {df.shape}, unique listing_id: {df['listing_id'].nunique()}, unique split_group: {df['split_group'].nunique()}")
    df_rest, df_test = hold_out_fold(df)
    df_train, df_val = hold_out_fold(df_rest)
    for name, df_split in [("train", df_train), ("val", df_val), ("test", df_test)]:
        logger.info(f"After split, {name}: {df_split.shape}, unique listing_id: {df_split['listing_id'].nunique()}")

    df_counts = pd.DataFrame({
        "train": df_train["image_label"].value_counts(),
        "val": df_val["image_label"].value_counts(),
        "test": df_test["image_label"].value_counts(),
    }).fillna(0).astype(int)
    logger.info(f"Photos per class and split:\n{df_counts.to_string()}")
    return df_train, df_val, df_test


def build_loaders(
    df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build DataLoaders for the train, val and test sets.

    The training loader uses a WeightedRandomSampler so each batch sees roughly equal numbers
    of each image type, compensating for the class imbalance in listing photos. Val and test
    keep their own class distribution and a fixed order.

    Args:
        df_train: Training split as returned by split_labels().
        df_val: Validation split as returned by split_labels().
        df_test: Test split as returned by split_labels().

    Returns:
        Tuple of (loader_train, loader_val, loader_test).
    """
    class_counts = df_train["label"].value_counts().sort_index()
    sample_weights = torch.DoubleTensor(df_train["label"].map(1.0 / class_counts).values.copy())
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    loader_train = DataLoader(ImageTypeDataset(df_train), batch_size=BATCH_SIZE, sampler=sampler)
    loader_val = DataLoader(ImageTypeDataset(df_val), batch_size=BATCH_SIZE, shuffle=False)
    loader_test = DataLoader(ImageTypeDataset(df_test), batch_size=BATCH_SIZE, shuffle=False)
    return loader_train, loader_val, loader_test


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


# SECTION training
def evaluate(model: nn.Module, loader: DataLoader, verbose: bool = True) -> float:
    """Evaluate the model on a DataLoader and return the macro F1 score.

    Args:
        model: Trained or partially trained model.
        loader: DataLoader to evaluate on.
        verbose: If True, print confusion matrix, precision, recall, and F1.

    Returns:
        Macro F1 score over the classes present in the labels or predictions.
    """
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for tensors, labels in loader:
            preds = model(tensors.to(DEVICE)).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    if verbose:
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))
        class_names = [LABEL_MAP_INV[i] for i in range(NUM_CLASSES)]
        df_cm = pd.DataFrame(cm, index=[f"true_{name}" for name in class_names], columns=class_names)
        precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
        recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
        logger.info(f"Confusion matrix:\n{df_cm.to_string()}")
        logger.info(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}")
    return f1


def train(model: nn.Module, loader_train: DataLoader, loader_val: DataLoader) -> nn.Module:
    """Train layer4 and fc, saving the checkpoint with the best val macro F1 to MODEL_PATH.

    Args:
        model: Model as returned by build_model().
        loader_train: Training DataLoader.
        loader_val: Validation DataLoader used to pick the best checkpoint.

    Returns:
        Model loaded with the best checkpoint weights.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    optimizer = torch.optim.Adam([
        {"params": model.layer4.parameters(), "lr": LR_LAYER4},
        {"params": model.fc.parameters(), "lr": LR_HEAD},
    ])
    criterion = nn.CrossEntropyLoss()
    best_f1 = 0.0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for tensors, labels in loader_train:
            tensors, labels = tensors.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(tensors), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_f1 = evaluate(model, loader_val, verbose=True)
        logger.info(f"Epoch {epoch + 1:>2}/{EPOCHS} — loss: {total_loss / len(loader_train):.4f}  val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), MODEL_PATH)
            logger.info(f"Saved checkpoint to {MODEL_PATH} (val F1={val_f1:.4f})")

    logger.info(f"Best val F1: {best_f1:.4f}")
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    return model


# SECTION inference
def load_model() -> nn.Module:
    """Load the saved model checkpoint from MODEL_PATH.

    Returns:
        Model in eval mode on DEVICE.
    """
    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    return model


def predict_listing(listing_id: str | int | list[str | int], model: nn.Module | None = None) -> pd.DataFrame:
    """Classify every saved tensor of one or more listings.

    Listings run in parallel threads; within a listing the photos go through the model one at a time.

    Args:
        listing_id: One listing ID or a list of them, each with a folder under IMAGES_DIR.
        model: Model to predict with. Loaded from MODEL_PATH when None.

    Returns:
        DataFrame with one row per photo and columns listing_id, hash, predicted_label, confidence.
    """
    if model is None:
        model = load_model()
    if not isinstance(listing_id, list):
        listing_id = [listing_id]

    n = len(listing_id)
    logger.info(f"Starting predictions for {n} listing(s)")
    completed = [0]
    lock = threading.Lock()

    def predict_one(lid):
        current_rows = []
        folder = os.path.join(IMAGES_DIR, str(lid))
        pt_files = sorted(f for f in os.listdir(folder) if f.endswith(".pt"))

        with torch.no_grad():
            for filename in pt_files:
                tensor = torch.load(os.path.join(folder, filename), weights_only=True)
                probs = torch.softmax(model(NORMALIZE(tensor).unsqueeze(0).to(DEVICE)), dim=1).squeeze(0)
                pred_idx = int(probs.argmax().item())
                current_rows.append({
                    "listing_id": lid,
                    "hash": filename[:-3],
                    "predicted_label": LABEL_MAP_INV[pred_idx],
                    "confidence": round(probs[pred_idx].item(), 4),
                })

        with lock:
            completed[0] += 1
            logger.info(f"({completed[0]}/{n}) Completed listing {lid}")

        return current_rows

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(predict_one, lid) for lid in listing_id]

    result = [row for f in futures for row in f.result()]
    return pd.DataFrame(result)


def filter_predictions(
    df_preds: pd.DataFrame,
    df_labels: pd.DataFrame | None = None,
    filter_actual_labels: str | tuple[str, ...] | list[str] | None = None,
    filter_predicted_labels: str | tuple[str, ...] | list[str] | None = None,
    show_wrong_only: bool = False,
    min_confidence: float | None = None,
) -> pd.DataFrame:
    """Attach true labels to predictions and filter by label, confidence, and correctness.

    Predictions whose hash has no row in df_labels (photos that were never labelled) are kept
    with the true label "unlabelled". Select them with filter_actual_labels="unlabelled".
    show_wrong_only leaves them out, because they have no true label to compare with.

    Args:
        df_preds: DataFrame as returned by predict_listing(), with columns listing_id, hash,
            predicted_label, confidence.
        df_labels: Optional DataFrame as returned by load_labels(), merged in on hash to attach
            the true image_label and the url. Required with filter_actual_labels or show_wrong_only.
        filter_actual_labels: If set, only keep rows whose image_label is this label or one of these labels.
        filter_predicted_labels: If set, only keep rows whose predicted_label is this label or one of these labels.
        show_wrong_only: If True, only keep labelled rows where predicted_label differs from image_label.
        min_confidence: If set, only keep rows with confidence >= this value.

    Returns:
        Filtered DataFrame, with added image_label and url columns when df_labels is given.
    """
    if (show_wrong_only or filter_actual_labels is not None) and df_labels is None:
        raise ValueError("df_labels is required with filter_actual_labels or show_wrong_only")

    df_preds = df_preds.copy()

    if df_labels is not None:
        logger.info(f"Before merge — df_preds: {df_preds.shape}, unique hash: {df_preds['hash'].nunique()}, NaN hash: {df_preds['hash'].isna().sum()}")
        logger.info(f"Before merge — df_labels: {df_labels.shape}, unique hash: {df_labels['hash'].nunique()}, NaN hash: {df_labels['hash'].isna().sum()}")
        df_preds = df_preds.merge(df_labels[['hash', 'image_label', 'url']], on='hash', how='left')
        df_preds['image_label'] = df_preds['image_label'].fillna('unlabelled')
        logger.info(f"After merge — df_preds: {df_preds.shape}, unlabelled rows: {(df_preds['image_label'] == 'unlabelled').sum()}")

    if filter_actual_labels is not None:
        if isinstance(filter_actual_labels, str):
            filter_actual_labels = (filter_actual_labels,)
        logger.info(f'Before filter for {filter_actual_labels = }: {df_preds.shape}')
        df_preds = df_preds.loc[df_preds['image_label'].isin(filter_actual_labels)]
        logger.info(f'After filter for {filter_actual_labels = }: {df_preds.shape}')

    if filter_predicted_labels is not None:
        if isinstance(filter_predicted_labels, str):
            filter_predicted_labels = (filter_predicted_labels,)
        logger.info(f'Before filter for {filter_predicted_labels = }: {df_preds.shape}')
        df_preds = df_preds.loc[df_preds['predicted_label'].isin(filter_predicted_labels)]
        logger.info(f'After filter for {filter_predicted_labels = }: {df_preds.shape}')

    if min_confidence is not None:
        df_preds = df_preds.loc[df_preds['confidence'] >= min_confidence]

    if show_wrong_only:
        df_preds = df_preds.loc[(df_preds['predicted_label'] != df_preds['image_label']) & (df_preds['image_label'] != 'unlabelled')]

    return df_preds.reset_index(drop=True)


def browse_predictions(
    df_preds: pd.DataFrame,
    sort_by: str | list[str] | None = None,
    ascending: bool | list[bool] = True,
) -> None:
    """Show each image in df_preds with its predicted label and confidence.

    Args:
        df_preds: DataFrame with columns listing_id, hash, predicted_label, confidence, and
            optionally image_label (the true label). When image_label is present it is shown
            alongside the prediction; otherwise only the prediction is shown.
        sort_by: Optional column name or list of column names to sort by before browsing,
            e.g. 'confidence' or ['predicted_label', 'confidence'].
        ascending: Sort order matching sort_by; a bool or list of bools.
    """
    if sort_by is not None:
        df_preds = df_preds.sort_values(sort_by, ascending=ascending)
    df_preds = df_preds.reset_index(drop=True)
    current = [0]

    title = f"{df_preds['listing_id'].nunique()} listing(s)"
    root = tk.Tk()
    root.title(f"Predictions — {title}")

    img_label = tk.Label(root)
    img_label.pack()

    info_var = tk.StringVar()
    tk.Label(root, textvariable=info_var, font=("Arial", 12, "bold")).pack(pady=5)

    progress_var = tk.StringVar()
    tk.Label(root, textvariable=progress_var, font=("Arial", 10)).pack()

    meta_var = tk.StringVar()
    tk.Label(root, textvariable=meta_var, font=("Courier", 9), fg="gray").pack()

    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=10)

    def show_current():
        if current[0] >= len(df_preds):
            root.destroy()
            return
        row = df_preds.iloc[current[0]]
        folder = os.path.join(IMAGES_DIR, str(row['listing_id']))
        tensor = torch.load(os.path.join(folder, f"{row['hash']}.pt"), weights_only=True)
        arr = (tensor.permute(1, 2, 0).numpy() * 255).astype("uint8")
        photo = ImageTk.PhotoImage(Image.fromarray(arr).resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.LANCZOS))
        img_label.config(image=photo)
        img_label.image = photo
        meta_var.set(f"listing_id: {row['listing_id']}  |  hash: {row['hash']}")
        if 'image_label' in df_preds.columns:
            info_var.set(f"True: {row['image_label']}  |  Predicted: {row['predicted_label']}  ({row['confidence']:.0%})")
        else:
            info_var.set(f"{row['predicted_label']}  ({row['confidence']:.0%})")
        progress_var.set(f"{current[0] + 1} / {len(df_preds)}")

    def advance(_=None):
        current[0] += 1
        show_current()

    def back(_=None):
        current[0] -= 1
        show_current()

    def copy_info(_=None):
        if current[0] >= len(df_preds):
            root.destroy()
            return
        row = df_preds.iloc[current[0]]
        pyperclip.copy(f'{row["url"]},{row["image_label"]},{row["listing_id"]},{row["hash"]}')

    tk.Button(btn_frame, text="Next (n / →)", width=15, command=advance).pack()
    root.bind("n", advance)
    root.bind("<Right>", advance)

    tk.Button(btn_frame, text="Back (b / ←)", width=15, command=back).pack()
    root.bind("b", back)
    root.bind("<Left>", back)

    tk.Button(btn_frame, text="Copy (c)", width=15, command=copy_info).pack()
    root.bind("c", copy_info)

    show_current()
    root.mainloop()


def browse_listing(listing_id: str) -> None:
    """Classify all photos of one listing and browse them from lowest to highest confidence.

    Args:
        listing_id: Listing folder name under IMAGES_DIR.
    """
    df_preds = predict_listing(listing_id)
    browse_predictions(df_preds, sort_by='confidence')


def browse_mispredictions() -> None:
    """Classify all labelled listings and browse two review sets, one window after the other.

    The first window shows unlabelled photos predicted with confidence >= 0.75, the second
    shows labelled photos the model got wrong with confidence >= 0.75.
    """
    df_labels = load_labels()
    listing_ids = df_labels['listing_id'].unique().tolist()
    df_preds = predict_listing(listing_ids)

    df_preds_filtered = filter_predictions(df_preds, df_labels=df_labels, filter_actual_labels='unlabelled', min_confidence=0.75)
    browse_predictions(df_preds_filtered, sort_by=['predicted_label', 'confidence'])

    df_preds_filtered = filter_predictions(df_preds, df_labels=df_labels, show_wrong_only=True, min_confidence=0.75)
    browse_predictions(df_preds_filtered, sort_by='confidence')


# SECTION main
if __name__ == "__main__":
    log_file = set_logging("image_type_classifier")
    logger.info(f"Training on {DEVICE}, logging to {log_file}")
    df_labels = load_labels()
    df_train, df_val, df_test = split_labels(df_labels)
    loader_train, loader_val, loader_test = build_loaders(df_train, df_val, df_test)
    model = train(build_model(), loader_train, loader_val)

    logger.info("Final evaluation on the test set")
    f1_test = evaluate(model, loader_test)
