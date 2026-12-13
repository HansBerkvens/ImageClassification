import logging

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from image_config import LABEL_MAP_INV, NUM_CLASSES
from image_tensors import load_image_tensor, load_labels
from model import DEVICE, MODEL_PATH, MODELS_DIR, NORMALIZE, build_model
from util import set_logging

# SECTION globals
EPOCHS = 30
BATCH_SIZE = 16
LR_HEAD = 1e-3
LR_LAYER4 = 1e-4  # lower than the new head, so the pretrained block adapts without losing its ImageNet features
SPLIT_FOLDS = 5  # 1 of 5 listing folds goes to test, then 1 of 5 of the rest to val: about 64/16/20
RANDOM_STATE = 23
logger = logging.getLogger("train")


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
        return NORMALIZE(load_image_tensor(listing_id, image_hash)), label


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


# SECTION training
def evaluate(model: nn.Module, loader: DataLoader, verbose: bool = True) -> float:
    """Evaluate the model on a DataLoader and return the macro F1 score.

    Args:
        model: Trained or partially trained model.
        loader: DataLoader to evaluate on.
        verbose: If True, log the confusion matrix, precision, recall, and F1.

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
    MODELS_DIR.mkdir(exist_ok=True)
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


# SECTION main
if __name__ == "__main__":
    log_file = set_logging("train")
    logger.info(f"Training on {DEVICE}, logging to {log_file}")
    df_labels = load_labels()
    df_train, df_val, df_test = split_labels(df_labels)
    loader_train, loader_val, loader_test = build_loaders(df_train, df_val, df_test)
    model = train(build_model(), loader_train, loader_val)

    logger.info("Final evaluation on the test set")
    f1_test = evaluate(model, loader_test)
