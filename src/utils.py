from __future__ import annotations
import json, re, html
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ==========================================================
#  Utility functions for saving JSON, reporting metrics,
#  and cleaning raw text before vectorization
# ==========================================================


def save_json(obj, path: str):
    """
    Save any Python object (usually a dict) to a JSON file with indentation.

    Parameters
    ----------
    obj : dict or list
        Object to save (e.g., evaluation report, label mapping, etc.)
    path : str
        Destination file path (e.g., 'models/text_xgb.json')

    Why:
    - Centralized function ensures consistent JSON formatting across all saves.
    - Useful for saving model metadata, validation metrics, and label maps.
    """
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def classification_report_frame(y_true, y_pred, labels=None):
    """
    Compute a structured classification report as a Python dictionary.

    Returns accuracy, precision, recall, F1-score, support, and confusion matrix.

    Parameters
    ----------
    y_true : list or array-like
        Ground-truth labels from validation data.
    y_pred : list or array-like
        Predicted labels from the model.
    labels : list, optional
        List of class labels (e.g., ['negative', 'positive']).
        Ensures consistent ordering across metrics and confusion matrix.

    Returns
    -------
    dict
        {
          "accuracy": float,
          "precision": [...],
          "recall": [...],
          "f1": [...],
          "support": [...],
          "labels": [...],
          "confusion_matrix": [...]
        }

    Why:
    - Easier to export or visualize metrics in JSON form.
    - Used by text_xgb_json.py to store model performance summaries.
    """
    # Overall accuracy across all validation samples
    acc = accuracy_score(y_true, y_pred)

    # Class-wise precision, recall, F1, and support counts
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    # Confusion matrix for detailed class error inspection
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": acc,
        "precision": prec.tolist(),
        "recall": rec.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "labels": labels if labels else sorted(list(pd.Series(y_true).unique())),
        "confusion_matrix": cm.tolist(),
    }


# ==========================================================
#  Regex patterns for text preprocessing
# ==========================================================

# Match full URLs (e.g., http://example.com)
_url_re = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
# Match HTML tags (e.g., <div>, <br>)
_html_tag_re = re.compile(r"<[^>]+>")
# Match non-alphabetic characters (digits, punctuation, symbols)
_non_alpha_re = re.compile(r"[^a-z\s]")
# Match multiple whitespace sequences (e.g., extra spaces)
_ws_re = re.compile(r"\s+")


def clean_text(s: str) -> str:
    """
    Lightweight text cleaning for product reviews.

    This function removes noise while retaining important words
    to make feature extraction (TF-IDF, LSA) more effective.

    Steps:
      1. Lowercase text
      2. Remove URLs (http, www links)
      3. Unescape HTML entities (&amp;, &lt;, etc.)
      4. Remove HTML tags (<b>, <div>)
      5. Keep only alphabetic characters (remove digits/punctuation)
      6. Collapse multiple spaces into one

    Example
    -------
    >>> clean_text("This is <b>amazing!</b> Great value!! Visit http://link.com")
    'this is amazing great value'

    Why:
    - Makes vocabulary consistent for vectorization
    - Improves model accuracy by focusing on real content words
    - Simplifies tokens for explainability and visualization
    """
    s = s or ""               # handle None or NaN
    s = s.lower()             # standardize case
    s = _url_re.sub(" ", s)   # remove URLs
    s = html.unescape(s)      # decode HTML entities
    s = _html_tag_re.sub(" ", s)  # strip HTML tags
    s = _non_alpha_re.sub(" ", s) # remove digits/punctuations
    s = _ws_re.sub(" ", s).strip()  # normalize spaces
    return s