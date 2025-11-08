"""
main.py
=========
Entry point of the Retail Multimodal Quality Control System.

This file uses the Typer CLI framework to provide 3 main commands:
1. text-train   → Train and evaluate the XGBoost text sentiment model
2. image-check  → Use OpenAI Vision API to detect misdelivery or defects in product images
3. fuse         → Combine (fuse) text and image predictions to flag potential issues

Usage examples:
---------------
$ python main.py text-train
$ python main.py image-check --input-csv sample_data/image_checks.csv
$ python main.py fuse --sentiment-csv models/text_val_preds.csv --image-json models/image_checks_output.json
"""

from __future__ import annotations
import os
import typer
from rich import print

# Import local modules (text, image, and fusion logic)
from src.text_xgb_json import train_text_xgb_from_json
from src.vision_openai import image_check_csv
from src.fuse import fuse_sentiment_and_image

# Initialize Typer CLI app
app = typer.Typer(add_completion=False)

# ------------------------------------------------------------
# 1️⃣ Train Text Model Command
# ------------------------------------------------------------
@app.command("text-train")
def text_train(
    json_path: str = typer.Option("train.json", help="Path to train.json with keys 'reviews' and 'sentiments'"),
    use_lsa: bool = typer.Option(True, help="Apply TruncatedSVD to TF-IDF to get dense embeddings"),
    svd_dim: int = typer.Option(300, help="Embedding dimension if LSA is used"),
    val_size: float = typer.Option(0.2, help="Holdout fraction for validation"),
    random_state: int = typer.Option(42, help="Random seed for reproducibility"),
):
    """
    Train and evaluate the sentiment classification model (XGBoost)
    using text reviews from the provided JSON dataset.
    """
    res = train_text_xgb_from_json(
        json_path=json_path,
        val_size=val_size,
        random_state=random_state,
        use_lsa=use_lsa,
        svd_dim=svd_dim
    )

    # Print model performance results
    print("[bold green]✅ Text model (XGBoost) trained and evaluated![/bold green]")
    print(res["val_report"])
    print(f"[bold cyan]{res['feature_note']}[/bold cyan]")
    print("[bold cyan]Validation predictions saved to models/text_val_preds.csv[/bold cyan]")


# ------------------------------------------------------------
# 2️⃣ Run Image Quality & Misdelivery Check Command
# ------------------------------------------------------------
@app.command("image-check")
def image_check(
    input_csv: str = typer.Option(..., help="CSV with order_id,product_name,customer_image_path,(catalog_image_path)"),
    out_json: str = typer.Option("models/image_checks_output.json"),
    model: str = typer.Option("gpt-4o-mini", help="OpenAI Vision model name")
):
    """
    Uses OpenAI Vision API to compare each product image (customer-uploaded)
    with the catalog reference image and detect:
      - Misdeliveries (wrong product)
      - Defects or damages
    """
    results = image_check_csv(input_csv, out_json, model=model)
    print(f"[bold green]✅ Image checks saved to {out_json}[/bold green]")
    print(f"[bold cyan]Processed {len(results)} rows[/bold cyan]")


# ------------------------------------------------------------
# 3️⃣ Fuse Text + Image Results Command
# ------------------------------------------------------------
@app.command("fuse")
def fuse(
    sentiment_csv: str = typer.Option(..., help="CSV from text validation/predictions with neg_prob"),
    image_json: str = typer.Option(..., help="JSON from image-check"),
    out_csv: str = typer.Option("models/fused_flags.csv"),
    text_neg_thresh: float = typer.Option(0.6, help="Threshold for flagging negative sentiment"),
    image_conf_thresh: float = typer.Option(0.7, help="Confidence threshold for flagging image issues"),
):
    """
    Combines (fuses) text sentiment predictions and image inspection results.
    Flags an order if either:
      - The review sentiment is negative, OR
      - The image check shows a product mismatch or visible defect.
    """
    df = fuse_sentiment_and_image(sentiment_csv, image_json, out_csv, text_neg_thresh, image_conf_thresh)
    print(f"[bold green]✅ Fusion results saved to {out_csv}[/bold green]")

    # Show preview of combined flags
    print(df[[
        "neg_prob", "product_match", "defect_present",
        "confidence_0to1", "flag_text", "flag_image", "flag_overall"
    ]].head())


# ------------------------------------------------------------
# CLI Entry Point
# ------------------------------------------------------------
if __name__ == "__main__":
    # Enables command-line execution via Typer (e.g., python main.py text-train)
    app()