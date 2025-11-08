----- BC3415 Individual Project -----


---> Technical Approach (A)

🧠 AI-Based Retail Product Quality Check

🎯 Objective

This project automates product quality checking for e-commerce platforms using text and image analysis.
It detects whether a product is defective, mismatched, or associated with a negative review — helping retailers identify problematic orders automatically.

⸻

🗂️ Project Structure

retail_multimodal_openai_xgb_json/

•	train.json → dataset of reviews and their sentiments.
•	src/text_xgb_json.py → code to train and evaluate the text sentiment model.
•	src/vision_openai.py → handles product image inspection through OpenAI Vision.
•	src/utils.py → helper functions for text cleaning and evaluation metrics.
•	main.py → command-line interface to run training or image checking.
•	app.py → the Streamlit UI that combines everything for live demo.”


⸻

📚 Dataset
	•	Text Dataset → train.json (contains reviews and sentiment labels)
	•	Shape: ~7401 rows × 2 columns (reviews, sentiments)
	•	Labels: 1 → Positive, 0 → Negative
	•	Image Dataset → sample_data/image_checks.csv
	•	Two images per product:
	•	Customer Image: actual product received
	•	Catalog Image: reference of how the product should look

⸻


⚙️ How to Run the Project


1️⃣ Install Dependencies

pip install -r requirements.txt

2️⃣ Set Your OpenAI API Key

export OPENAI_API_KEY="your_api_key_here"      # macOS/Linux
setx OPENAI_API_KEY "your_api_key_here"        # Windows

3️⃣ Run the Streamlit App

streamlit run app.py


(Pretrained models are included — no need to retrain.)

⸻

🧠 What Happens Inside:
	1.	Text Model (XGBoost)
	•	Cleans and vectorizes reviews using TF-IDF
	•	Reduces features using LSA (keeps only important dimensions)
	•	Trains an XGBoost classifier (≈90% accuracy)
	•	Outputs sentiment as positive or negative
	2.	Image Model (OpenAI Vision)
	•	Compares the customer image and catalog image
	•	Detects defects like tears, scratches, or mismatches
	•	Returns structured JSON with confidence scores
	3.	Fusion
	•	Combines both results
	•	Flags an order if either review is negative or image shows defect

⸻

📊 Sample Results

Text Model Evaluation (models/text_xgb.json):

Accuracy: 90.07%
F1-score (positive): 0.94

Image Output (models/image_checks_output.json):


"product_match": false,
"predicted_product_name": "Adidas Sneakers",
"defect_present": false,
"defect_types": [],
"defect_severity": "none",
"confidence_0to1": 0.95,
"reasoning_brief": "The image shows Adidas sneakers, which do not match the expected product name of Adidas slippers.",
"order_id": 1002,
"product_name_input": "Adidas Slippers"
  


⸻

💻 Streamlit Interface
	•	Input product review text
	•	Upload product image + catalog image
	•	See:
	•	Sentiment prediction
	•	Image quality check
	•	Final decision (OK / Flagged)

⸻

          ┌──────────────────┐
          │  Reviews (text)  │
          └──────┬───────────┘
                 │  neg_prob >= 0.6
                 ▼
          ┌──────────────────┐
          │  Image results   │
          └──────┬───────────┘
                 │  defect or mismatch + high confidence
                 ▼
          ┌──────────────────────────────┐
          │           FUSE.PY            │
          │ flag_text  OR  flag_image    │
          └──────────────┬───────────────┘
                         ▼
             Final Report (CSV)



🧩 Optional: Retrain the Model

If you wish to retrain the sentiment model from scratch:


python main.py text-train --use-lsa --svd-dim 300 --val-size 0.2 --random-state 42


This recreates new model files inside the models/ folder.


⸻
🏁 Summary

This project combines:
	•	Text-based sentiment analysis (XGBoost)
	•	Image-based defect detection (OpenAI Vision)
	•	Streamlit app for real-time predictions

