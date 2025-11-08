# app.py
import os
import io
import base64
import mimetypes
import joblib
import json
import numpy as np
import pandas as pd
import streamlit as st

from openai import OpenAI

# Reuse your cleaning util
from src.utils import clean_text
# Reuse your image function if you prefer (commented alternative shown below)
# from src.vision_openai import image_check_one as image_check_one_backend


# ---------- Text model loader ----------
@st.cache_resource
def load_text_pipeline():
    import json

    # core artifacts
    tfidf = joblib.load("models/tfidf.joblib")
    xgb = joblib.load("models/text_xgb.joblib")
    svd = joblib.load("models/svd.joblib") if os.path.exists("models/svd.joblib") else None

    # read labels from JSON (not joblib)
    labels = None
    if os.path.exists("models/label_map.json"):
        with open("models/label_map.json", "r") as f:
            obj = json.load(f)
            labels = obj.get("labels")
    elif os.path.exists("models/text_xgb.json"):
        with open("models/text_xgb.json", "r") as f:
            obj = json.load(f)
            labels = obj.get("labels")

    # pick index for 'negative' probability
    if labels and "negative" in labels:
        neg_idx = labels.index("negative")
    else:
        # fallback if label list missing: treat column 0 as negative
        neg_idx = 0

    return tfidf, svd, xgb, labels, neg_idx


def predict_sentiment(text: str, thresh: float = 0.6):
    tfidf, svd, xgb, labels, neg_idx = load_text_pipeline()
    x = clean_text(text)
    Xv = tfidf.transform([x])
    if svd is not None:
        Xv = svd.transform(Xv)

    proba = xgb.predict_proba(Xv)[0]  # shape (n_classes,)
    # robust decode
    if labels is None:
        y_pred_idx = int(np.argmax(proba))
        label_pred = str(y_pred_idx)
    else:
        y_pred_idx = int(np.argmax(proba))
        label_pred = labels[y_pred_idx]

    neg_prob = float(proba[neg_idx])
    flag_text = int(neg_prob >= thresh)
    return {
        "label_pred": label_pred,
        "neg_prob": neg_prob,
        "flag_text": flag_text,
    }


# ---------- OpenAI Vision helpers (Chat Completions + JSON mode) ----------
def _b64_bytes(b: bytes) -> str:
    return base64.b64encode(b).decode("utf-8")

def _mime_from_name(name: str) -> str:
    mt, _ = mimetypes.guess_type(name)
    return mt or "image/jpeg"

def image_check_one_streamlit(customer_file, expected_name: str, catalog_file=None, model="gpt-4o-mini"):
    """
    Streamlit-friendly variant.
    customer_file / catalog_file are UploadedFile or None.
    """
    client = OpenAI()

    system_prompt = (
        "You are a retail QC assistant. Tasks:\n"
        "1) Verify if the customer image matches the expected product name (and optional catalog image).\n"
        "2) Detect visible defects: scratch, crack, tear, stain, discoloration, broken/missing part.\n"
        "Respond ONLY with a single JSON object containing exactly:\n"
        "{\n"
        '  \"product_match\": boolean,\n'
        '  \"predicted_product_name\": string,\n'
        '  \"defect_present\": boolean,\n'
        '  \"defect_types\": [string,...],\n'
        '  \"defect_severity\": \"none\" | \"minor\" | \"moderate\" | \"severe\",\n'
        '  \"confidence_0to1\": number between 0 and 1,\n'
        '  \"reasoning_brief\": string\n'
        "}\n"
        "No extra commentary outside JSON."
    )

    user_content = [{"type": "text", "text": f"Expected product name: {expected_name}"}]

    # Customer image
    c_bytes = customer_file.read()
    c_mime = _mime_from_name(customer_file.name)
    user_content.append({
        "type": "image_url",
        "image_url": {"url": f"data:{c_mime};base64,{_b64_bytes(c_bytes)}"}
    })

    # Catalog image (optional)
    if catalog_file is not None:
        k_bytes = catalog_file.read()
        k_mime = _mime_from_name(catalog_file.name)
        user_content.extend([
            {"type": "text", "text": "Catalog reference image:"},
            {"type": "image_url", "image_url": {"url": f"data:{k_mime};base64,{_b64_bytes(k_bytes)}"}}
        ])

    resp = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.1,
    )
    content = resp.choices[0].message.content


# Optional: Debug toggle to see raw response JSON from OpenAI
    if st.checkbox("Show raw vision JSON reply", value=False):
        st.code(content, language="json")
    # Safe parse
    try:
        out = json.loads(content)
    except Exception as e:
        out = {
            "product_match": False,
            "predicted_product_name": "",
            "defect_present": False,
            "defect_types": [],
            "defect_severity": "none",
            "confidence_0to1": 0.0,
            "reasoning_brief": f"JSON parse error: {e}",
        }

    # Normalize + clamp
    out["product_match"] = bool(out.get("product_match", False))
    out["predicted_product_name"] = str(out.get("predicted_product_name", ""))
    out["defect_present"] = bool(out.get("defect_present", False))
    dt = out.get("defect_types", [])
    if not isinstance(dt, list): dt = [str(dt)]
    out["defect_types"] = dt
    out["defect_severity"] = str(out.get("defect_severity", "none"))
    try:
        conf = float(out.get("confidence_0to1", 0.0))
    except Exception:
        conf = 0.0
    out["confidence_0to1"] = max(0.0, min(1.0, conf))
    out["reasoning_brief"] = str(out.get("reasoning_brief", ""))

    return out


# ---------- Streamlit UI ----------
st.set_page_config(page_title="Retail QC Demo", page_icon="🛒", layout="centered")
st.title("🛒 Retail QC: Sentiment + Image Defect/Misdelivery")

with st.sidebar:
    st.header("Settings")
    text_thresh = st.slider("Text negative threshold (flag if neg_prob ≥ t)", 0.0, 1.0, 0.60, 0.01)
    image_conf_thresh = st.slider("Image confidence threshold", 0.0, 1.0, 0.70, 0.01)
    model_choice = st.selectbox("Vision model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
    st.markdown("**Note:** set `OPENAI_API_KEY` in your shell before running.")

tabs = st.tabs(["Text sentiment", "Image QC", "Fusion"])

# --- Tab 1: Text sentiment ---
with tabs[0]:
    st.subheader("Text sentiment (XGBoost)")
    review = st.text_area("Paste a review", height=150, placeholder="e.g., Item arrived broken and packaging was torn...")
    if st.button("Predict sentiment", type="primary"):
        if not review.strip():
            st.warning("Please paste a review.")
        else:
            res = predict_sentiment(review, thresh=text_thresh)
            st.write({
                "label_pred": res["label_pred"],
                "neg_prob": round(res["neg_prob"], 4),
                "flag_text": int(res["flag_text"]),
            })
            st.progress(min(1.0, res["neg_prob"]))

# --- Tab 2: Image QC ---
with tabs[1]:
    st.subheader("Image misdelivery / defect check (OpenAI Vision)")
    expected_name = st.text_input("Expected product name (from order)", value="")
    customer_img = st.file_uploader("Customer image (received item)", type=["jpg", "jpeg", "png"])
    catalog_img = st.file_uploader("Catalog image (optional - correct product reference)", type=["jpg", "jpeg", "png"])

    if st.button("Check image", type="primary"):
        if not expected_name.strip():
            st.warning("Enter expected product name.")
        elif customer_img is None:
            st.warning("Upload a customer image.")
        else:
            with st.spinner("Calling OpenAI Vision..."):
                # Either use the in-file function:
                out = image_check_one_streamlit(customer_img, expected_name, catalog_img, model=model_choice)
                # Or if you prefer to use your backend function reading from disk:
                # out = image_check_one_backend(customer_image_path, expected_name, catalog_image_path, model=model_choice)

            st.write("### 🧾 Vision Verdict")

            col1, col2, col3 = st.columns(3)
            col1.metric("🧠 Product Match", "✅ Yes" if out["product_match"] else "❌ No")
            col2.metric("🩹 Defect Present", "⚠️ Yes" if out["defect_present"] else "No")
            col3.metric("📈 Confidence", f"{out['confidence_0to1']*100:.1f}%")

            st.write("**Predicted Product Name:**", out.get("predicted_product_name", "N/A"))
            st.write("**Defect Type(s):**", ", ".join(out.get("defect_types", [])) or "None")
            st.write("**Severity:**", out.get("defect_severity", "N/A").capitalize())
            st.info(out.get("reasoning_brief", ""))

            # Flag logic (image)
            flag_image = (not out["product_match"]) or (out["defect_present"] and out["confidence_0to1"] >= image_conf_thresh)
            st.write({"flag_image": int(flag_image)})

# --- Tab 3: Fusion ---
with tabs[2]:
    st.subheader("Fusion (Text + Image)")

    # Inputs
    review_f = st.text_area("Review text (for fusion)", height=120, placeholder="Type the review again (or paste) ...")
    expected_name_f = st.text_input("Expected product name (for fusion)", value="")
    customer_img_f = st.file_uploader("Customer image (for fusion)", type=["jpg", "jpeg", "png"], key="fusion_cust")
    catalog_img_f = st.file_uploader("Catalog image (optional)", type=["jpg", "jpeg", "png"], key="fusion_cat")

    if st.button("Run Fusion", type="primary"):
        missing = []
        if not review_f.strip(): missing.append("review text")
        if customer_img_f is None: missing.append("customer image")
        if not expected_name_f.strip(): missing.append("expected product name")
        if missing:
            st.warning("Missing: " + ", ".join(missing))
        else:
            # Text
            text_res = predict_sentiment(review_f, thresh=text_thresh)
            # Image
            with st.spinner("Calling OpenAI Vision..."):
                img_res = image_check_one_streamlit(customer_img_f, expected_name_f, catalog_img_f, model=model_choice)

            flag_image = (not img_res["product_match"]) or (img_res["defect_present"] and img_res["confidence_0to1"] >= image_conf_thresh)
            flag_overall = int(text_res["flag_text"] == 1 or flag_image)

            st.write("**Text result**")
            st.json(text_res)

            
            st.write("### 🖼️ Image QC Result")

            col1, col2, col3 = st.columns(3)
            col1.metric("🧠 Product Match", "✅ Yes" if img_res["product_match"] else "❌ No")
            col2.metric("🩹 Defect Present", "⚠️ Yes" if img_res["defect_present"] else "No")
            col3.metric("📈 Confidence", f"{img_res['confidence_0to1']*100:.1f}%")

            st.write("**Predicted Product Name:**", img_res.get("predicted_product_name", "N/A"))
            st.write("**Defect Type(s):**", ", ".join(img_res.get("defect_types", [])) or "None")
            st.write("**Severity:**", img_res.get("defect_severity", "N/A").capitalize())
            st.info(img_res.get("reasoning_brief", ""))
            st.write("### 🚩 Final QC Flags")

            if flag_overall:
                st.error("⚠️ **Issue detected!** — Either sentiment is negative or image shows a defect/misdelivery.")
            else:
                st.success("✅ **All good!** — Product and sentiment look fine.")

            cols = st.columns(3)
            cols[0].metric("📝 Text Flag", "1" if text_res["flag_text"] else "0")
            cols[1].metric("🖼️ Image Flag", "1" if flag_image else "0")
            cols[2].metric("🚩 Overall Flag", "1" if flag_overall else "0")

st.caption("Demo UI • Streamlit • uses your saved XGBoost + OpenAI Vision JSON mode")