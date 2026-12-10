import os
import tkinter as tk
import datetime

import pyperclip
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageTk
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from image_config import IMAGE_CLASSES

# SECTION globals
IMAGES_DIR = "images"
MODELS_DIR = "models"
LABELS_CSV = "image_labels.csv"
PRETRAINED_MODEL = models.resnet18(weights="IMAGENET1K_V1")
PRETRAINED_MODEL = models.resnet50(weights="IMAGENET1K_V2")
MODEL_PATH = os.path.join(MODELS_DIR, "image_type_classifier.pth")
EPOCHS = 30
BATCH_SIZE = 16
LR = 1e-3
VAL_SPLIT = 0.2
RANDOM_STATE = 23
NUM_CLASSES = len(IMAGE_CLASSES)
LABEL_MAP = {label: idx for idx, label in enumerate(IMAGE_CLASSES)}
LABEL_MAP_INV = {idx: label for label, idx in LABEL_MAP.items()}
DISPLAY_SIZE = 672
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'{DEVICE = }')


class ImageTypeDataset(Dataset):
    """Dataset of funda listing images labelled by image type.

    Args:
        records: List of (url, listing_id, label) tuples where label is an int index into LABEL_MAP.
    """

    def __init__(self, records: list[tuple[str, str, int, str]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        url, listing_id, label, hash = self.records[idx]
        tensor = torch.load(f"{IMAGES_DIR}/{listing_id}/{hash}.pt", weights_only=True)
        return tensor, label


def now():
    return f'{datetime.datetime.now().strftime("%H:%M:%S")}\t\t'


def load_labels() -> pd.DataFrame:
    """Read and clean image_labels.csv.

    Deduplicates on URL, drops rows whose tensor file does not exist on disk,
    and maps string image_label values to integer class indices via LABEL_MAP.

    Returns:
        DataFrame with columns url, image_label, listing_id, label (int).
    """
    df = pd.read_csv(LABELS_CSV)
    df = df.drop_duplicates(subset="url")
    df = df[df.apply(
        lambda row: os.path.exists(f"{IMAGES_DIR}/{row['listing_id']}/{row['hash']}.pt"),
        axis=1,
    )].copy()
    df["label"] = df["image_label"].map(LABEL_MAP).astype(int)
    return df.reset_index(drop=True)


# SECTION model
def build_model() -> nn.Module:
    """Load pretrained ResNet-18 with a NUM_CLASSES head replacing the original classifier.

    The backbone is fully frozen; only the final linear layer is trainable.

    Returns:
        Model moved to DEVICE.
    """
    model = PRETRAINED_MODEL
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)


def build_loaders(df: pd.DataFrame) -> tuple[DataLoader, DataLoader]:
    """Split labels into train/val and build DataLoaders.

    Uses a WeightedRandomSampler on the training set so each batch sees
    roughly equal numbers of each image type, compensating for the
    natural class imbalance in funda listings.

    Args:
        df: Cleaned labels DataFrame as returned by load_labels().

    Returns:
        Tuple of (loader_train, loader_val).
    """
    df_train, df_val = train_test_split(
        df, test_size=VAL_SPLIT, stratify=df["label"], random_state=RANDOM_STATE
    )

    dataset_train = ImageTypeDataset(list(zip(df_train["url"], df_train["listing_id"], df_train["label"], df_train['hash'])))
    dataset_val = ImageTypeDataset(list(zip(df_val["url"], df_val["listing_id"], df_val["label"], df_val['hash'])))

    class_counts = df_train["label"].value_counts().sort_index()
    sample_weights = torch.DoubleTensor(df_train["label"].map(1.0 / class_counts).values.copy())
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    loader_train = DataLoader(dataset_train, batch_size=BATCH_SIZE, sampler=sampler)
    loader_val = DataLoader(dataset_val, batch_size=BATCH_SIZE, shuffle=False)
    return loader_train, loader_val


# SECTION training
def evaluate(model: nn.Module, loader: DataLoader, verbose: bool = True) -> float:
    """Evaluate the model on a DataLoader and return macro F1 score.

    Args:
        model: Trained or partially trained model.
        loader: DataLoader to evaluate on.
        verbose: If True, print confusion matrix, precision, recall, and F1.

    Returns:
        Macro F1 score across all three classes.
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
        cm = confusion_matrix(all_labels, all_preds)
        labels = [LABEL_MAP_INV[i] for i in range(NUM_CLASSES)]
        df_cm = pd.DataFrame(cm, index=[f'true_{l}' for l in labels], columns=labels)
        print(df_cm.to_string())
        print(f"Precision: {precision_score(all_labels, all_preds, average='macro', zero_division=0):.4f}")
        print(f"Recall:    {recall_score(all_labels, all_preds, average='macro', zero_division=0):.4f}")
        print(f"F1:        {f1:.4f}")
    return f1


def train(model: nn.Module, loader_train: DataLoader, loader_val: DataLoader) -> nn.Module:
    """Train the model and save the best checkpoint by val macro F1 to MODEL_PATH.

    Args:
        model: Model to train (only model.fc parameters are updated).
        loader_train: Training DataLoader.
        loader_val: Validation DataLoader used to track the best checkpoint.

    Returns:
        Model loaded with the best checkpoint weights.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LR)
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
        print(f"Epoch {epoch + 1:>2}/{EPOCHS} — loss: {total_loss / len(loader_train):.4f}  val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  → saved (F1={val_f1:.4f})")

    print(f"\nBest val F1: {best_f1:.4f}")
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


def predict_listing(listing_id: str | list[str], model: nn.Module | None = None) -> pd.DataFrame:
    """Run the classifier on all saved tensors for one or more listings."""
    if model is None:
        model = load_model()
    if isinstance(listing_id, str):
        listing_id = [listing_id]

    n = len(listing_id)
    print(f'{now()}Starting predictions')
    completed = [0]
    lock = threading.Lock()

    def predict_one(lid):
        current_rows = []
        folder = os.path.join(IMAGES_DIR, str(lid))
        pt_files = sorted(f for f in os.listdir(folder) if f.endswith(".pt"))

        with torch.no_grad():  # ← ADD THIS
            for filename in pt_files:
                tensor = torch.load(os.path.join(folder, filename), weights_only=True).unsqueeze(0).to(DEVICE)
                probs = torch.softmax(model(tensor), dim=1).squeeze(0)
                pred_idx = int(probs.argmax().item())
                current_rows.append({
                    "listing_id": lid,
                    "hash": filename[:-3],
                    "predicted_label": LABEL_MAP_INV[pred_idx],
                    "confidence": round(probs[pred_idx].item(), 4),
                })

        with lock:
            completed[0] += 1
            print(f'{now()}({completed[0]}/{n}) Completed listing {lid}')

        return current_rows

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(predict_one, lid) for lid in listing_id]

    result = [row for f in futures for row in f.result()]
    return pd.DataFrame(result)


def filter_predictions(
    df_preds: pd.DataFrame,
    df_labels: pd.DataFrame | None = None,
    filter_actual_labels=None,
    filter_predicted_labels=None,
    show_wrong_only: bool = False,
    min_confidence: float | None = None,
) -> pd.DataFrame:
    """Attach true labels to predictions and filter by predicted label, confidence, and correctness.

    Predictions whose hash has no matching row in df_labels (images that were never manually
    labelled) are kept and assigned the sentinel true label "unlabelled" rather than being
    dropped, since they always count as a mismatch under show_wrong_only and are worth reviewing.

    Args:
        df_preds: DataFrame as returned by predict_listing(), with columns listing_id, hash,
            predicted_label, confidence.
        df_labels: Optional DataFrame as returned by load_labels(), merged in on hash to attach
            the true image_label. Required when show_wrong_only=True.
        show_labels: If set, only keep rows whose predicted_label is in this collection.
        show_wrong_only: If True, only keep rows where predicted_label differs from image_label.
        min_confidence: If set, only keep rows with confidence >= this value.

    Returns:
        Filtered DataFrame, with an added image_label column when df_labels is given.
    """
    if show_wrong_only and df_labels is None:
        raise ValueError("df_labels is required when show_wrong_only=True")

    df_preds = df_preds.copy()

    if df_labels is not None:
        print(f"Before merge — df_preds: {df_preds.shape}, unique hash: {df_preds['hash'].nunique()}, NaN hash: {df_preds['hash'].isna().sum()}")
        print(f"Before merge — df_labels: {df_labels.shape}, unique hash: {df_labels['hash'].nunique()}, NaN hash: {df_labels['hash'].isna().sum()}")
        df_preds = df_preds.merge(df_labels[['hash', 'image_label', 'url']], on='hash', how='left')
        df_preds['image_label'] = df_preds['image_label'].fillna('unlabelled')
        print(f"After merge — df_preds: {df_preds.shape}, unlabelled rows: {(df_preds['image_label'] == 'unlabelled').sum()}")

    if filter_actual_labels is not None:
        if isinstance(filter_actual_labels, str):
            filter_actual_labels = (filter_actual_labels,)
        print(f'Before filter for {filter_actual_labels = }: {df_preds.shape}')
        df_preds = df_preds.loc[df_preds['image_label'].isin(filter_actual_labels)]
        print(f'Before filter for {filter_actual_labels = }: {df_preds.shape}')

    if filter_predicted_labels is not None:
        if isinstance(filter_predicted_labels, str):
            filter_predicted_labels = (filter_predicted_labels,)
        print(f'Before filter for {filter_predicted_labels = }: {df_preds.shape}')
        df_preds = df_preds.loc[df_preds['predicted_label'].isin(filter_predicted_labels)]
        print(f'Before filter for {filter_predicted_labels = }: {df_preds.shape}')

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


def listing_specific_browsing():
    listing_id = '44408796'
    df_preds = predict_listing(listing_id)
    browse_predictions(df_preds, sort_by='confidence')


def loading_training_pipeline():
    # training the model
    df = load_labels()
    print(f"Dataset: {len(df)} images")
    print(df["image_label"].value_counts().to_string())

    loader_train, loader_val = build_loaders(df)
    model = build_model()
    model = train(model, loader_train, loader_val)

    print("\nFinal evaluation on validation set:")
    evaluate(model, loader_val)


def browse_mispredictions():
    df_labels = load_labels()
    listing_ids = df_labels['listing_id'].unique().tolist()
    df_preds = predict_listing(listing_ids)

    df_preds_filtered = filter_predictions(df_preds, df_labels=df_labels, filter_actual_labels='unlabelled', min_confidence=0.75)
    browse_predictions(df_preds_filtered, sort_by=['predicted_label', 'confidence'])

    df_preds_filtered = filter_predictions(df_preds, df_labels=df_labels, show_wrong_only=True, min_confidence=0.75)
    browse_predictions(df_preds_filtered, sort_by='confidence')


if __name__ == "__main__":
    pass
    1/0
    loading_training_pipeline()
