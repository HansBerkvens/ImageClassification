import argparse
import logging
import tkinter as tk

import pandas as pd
import pyperclip

from image_tensors import load_image_tensor, load_labels, tensor_to_photo
from model import predict_listing
from util import set_logging

# SECTION globals
LISTING_IDS = ["44408796"]  # default when run without --listing
BROWSE = False  # default when run without --browse
logger = logging.getLogger("predict")


# SECTION review tools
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
        photo = tensor_to_photo(load_image_tensor(row['listing_id'], row['hash']))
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


# SECTION command line
def parse_args() -> argparse.Namespace:
    """Read the listing IDs and the browse switch from the command line.

    Uses LISTING_IDS and BROWSE as defaults. Unknown arguments are logged and ignored, so the
    file also runs in an IDE console that passes arguments of its own.

    Returns:
        Namespace with listing (list of listing IDs) and browse (bool).
    """
    parser = argparse.ArgumentParser(description="Classify every photo of one or more listings.")
    parser.add_argument("--listing", nargs="+", default=LISTING_IDS, help="listing IDs, each a folder under images/")
    parser.add_argument("--browse", action="store_true", default=BROWSE, help="open a window to browse the predictions")
    args, unknown = parser.parse_known_args()
    if unknown:
        logger.warning(f"Ignoring unknown arguments: {unknown}")
    return args


# SECTION main
if __name__ == "__main__":
    log_file = set_logging("predict")
    args = parse_args()
    logger.info(f"Predicting listings {args.listing}, logging to {log_file}")

    df_preds = predict_listing(args.listing)
    df_counts = df_preds.groupby("listing_id")["predicted_label"].value_counts().unstack(fill_value=0)
    logger.info(f"Predicted photos per class and listing:\n{df_counts.to_string()}")
    logger.info(f"Predictions:\n{df_preds.to_string()}")

    if args.browse:
        browse_predictions(df_preds, sort_by="confidence")
