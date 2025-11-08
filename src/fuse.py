from __future__ import annotations
import json
import pandas as pd


def fuse_sentiment_and_image(
    sentiment_csv: str,
    image_json: str,
    out_csv: str,
    text_neg_thresh: float = 0.6,
    image_conf_thresh: float = 0.7
):
    # Load sentiment predictions (contains neg_prob for each review)
    sent = pd.read_csv(sentiment_csv)

    # Load image inspection results (from OpenAI Vision)
    with open(image_json, "r") as f:
        import json as _json
        img = pd.DataFrame(_json.load(f))

    # Keep only relevant image columns
    img_small = img[["order_id", "product_match", "defect_present", "defect_severity", "confidence_0to1"]].copy()

    # Reset index so both datasets align row by row
    sent = sent.reset_index().rename(columns={"index": "row_id"})
    img_small = img_small.reset_index().rename(columns={"index": "row_id"})

    # Merge text + image results
    df = pd.merge(sent, img_small, on="row_id", how="outer")

    # Flag negative sentiment reviews
    df["flag_text"] = (df["neg_prob"].fillna(0.0) >= text_neg_thresh).astype(int)

    # Flag image issues (mismatch or defect with high confidence)
    df["flag_image"] = (
        (~df["product_match"].fillna(True)) |
        ((df["defect_present"].fillna(False)) & (df["confidence_0to1"].fillna(0.0) >= image_conf_thresh))
    ).astype(int)

    # Final flag: 1 if either text or image is problematic
    df["flag_overall"] = ((df["flag_text"] == 1) | (df["flag_image"] == 1)).astype(int)

    # Save combined output
    df.to_csv(out_csv, index=False)
    return df