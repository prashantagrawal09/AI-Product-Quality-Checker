from __future__ import annotations
import os, json, base64, mimetypes
import pandas as pd
from typing import Dict, Any, Optional
from openai import OpenAI


# ------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------

def _b64(path: str) -> str:
    """Convert image file to base64 string for API transmission."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _mime(path: str) -> str:
    """Detect image MIME type (jpeg/png). Defaults to jpeg."""
    mt, _ = mimetypes.guess_type(path)
    return mt or "image/jpeg"


def _image_part_from_path(path: str) -> dict:
    """Prepare image data in correct OpenAI Vision format."""
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{_mime(path)};base64,{_b64(path)}"}
    }


def _safe_json_parse(text: str) -> Dict[str, Any]:
    """
    Safely parse model output JSON.
    Guarantees presence of all expected keys even if API response is malformed.
    """
    try:
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError("Top-level is not an object")
        out = {
            "product_match": bool(obj.get("product_match", False)),
            "predicted_product_name": str(obj.get("predicted_product_name", "")),
            "defect_present": bool(obj.get("defect_present", False)),
            "defect_types": obj.get("defect_types", []),
            "defect_severity": str(obj.get("defect_severity", "none")),
            "confidence_0to1": float(obj.get("confidence_0to1", 0.0)),
            "reasoning_brief": str(obj.get("reasoning_brief", "")),
        }
        # Ensure defect_types is a list and clamp confidence score to [0,1]
        if not isinstance(out["defect_types"], list):
            out["defect_types"] = [str(out["defect_types"])]
        out["confidence_0to1"] = max(0.0, min(1.0, out["confidence_0to1"]))
        return out
    except Exception as e:
        # Fallback in case the model’s response isn't valid JSON
        return {
            "product_match": False,
            "predicted_product_name": "",
            "defect_present": False,
            "defect_types": [],
            "defect_severity": "none",
            "confidence_0to1": 0.0,
            "reasoning_brief": f"JSON parse error: {e}",
        }


# ------------------------------------------------------------
# Core Vision Quality Check
# ------------------------------------------------------------

def image_check_one(
    customer_image_path: str,
    product_name: str,
    catalog_image_path: Optional[str] = None,
    model: str = "gpt-4o-mini",
) -> Dict[str, Any]:
    """
    Runs OpenAI Vision model to:
      1. Check if the image matches the expected product name (misdelivery check)
      2. Detect visible defects like scratches, tears, or cracks
    Returns a structured JSON verdict.
    """
    client = OpenAI()

    # Instruction for the AI model
    system_prompt = (
        "You are a retail QC assistant. Tasks:\n"
        "1) Verify if the customer image matches the expected product name (and optional catalog image).\n"
        "2) Detect visible defects: scratch, crack, tear, stain, discoloration, broken/missing part.\n"
        "Respond ONLY with a single JSON object containing exactly:\n"
        "{\n"
        '  "product_match": boolean,\n'
        '  "predicted_product_name": string,\n'
        '  "defect_present": boolean,\n'
        '  "defect_types": [string,...],\n'
        '  "defect_severity": "none" | "minor" | "moderate" | "severe",\n'
        '  "confidence_0to1": number between 0 and 1,\n'
        '  "reasoning_brief": string\n'
        "}\n"
        "No extra commentary outside JSON."
    )

    # Prepare input content: expected name + image(s)
    user_content = [
        {"type": "text", "text": f"Expected product name: {product_name}"},
        _image_part_from_path(customer_image_path),
    ]
    if catalog_image_path:
        user_content.extend([
            {"type": "text", "text": "Catalog reference image:"},
            _image_part_from_path(catalog_image_path),
        ])

    # Call OpenAI Vision model with JSON output format
    resp = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.1,
    )

    # Parse JSON output safely
    content = resp.choices[0].message.content
    return _safe_json_parse(content)


# ------------------------------------------------------------
# Batch Processing from CSV
# ------------------------------------------------------------

def image_check_csv(input_csv: str, out_json: str, model: str = "gpt-4o-mini"):
    """
    Reads a CSV file containing product_name, customer_image_path, and catalog_image_path.
    Runs image_check_one() for each row and saves all results into a JSON file.
    """
    df = pd.read_csv(input_csv)
    results = []

    for _, row in df.iterrows():
        cust_path = str(row.get("customer_image_path", "")).strip()
        prod = str(row.get("product_name", "")).strip()
        cat = str(row.get("catalog_image_path", "")).strip() if "catalog_image_path" in df.columns else None

        # Skip if customer image is missing
        if not cust_path or not os.path.exists(cust_path):
            results.append({"order_id": row.get("order_id", None), "error": "missing_or_invalid_customer_image"})
            continue

        # Run image comparison using OpenAI Vision
        verdict = image_check_one(
            customer_image_path=cust_path,
            product_name=prod,
            catalog_image_path=(cat if cat else None),
            model=model,
        )
        verdict["order_id"] = row.get("order_id", None)
        verdict["product_name_input"] = prod
        results.append(verdict)

    # Save structured results to JSON
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    return results