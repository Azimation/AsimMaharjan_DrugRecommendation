# Local Drug Recommender

import joblib
import numpy as np
import pandas as pd
import re, html
from textblob import TextBlob
from scipy.sparse import hstack
import tkinter as tk
from tkinter import ttk, messagebox


# Load models and encoders

save_path = "C:\\Users\\user\\Desktop\\FYP-II\\"  # <-- change this to your folder
model = joblib.load(save_path + 'xgb_drug_recommender.pkl')
tfidf = joblib.load(save_path + 'tfidf_vectorizer.pkl')
scaler = joblib.load(save_path + 'scaler.pkl')
le_drug = joblib.load(save_path + 'drug_encoder.pkl')
le_cond = joblib.load(save_path + 'condition_encoder.pkl')


# Filter valid conditions

valid_conditions = [c for c in le_cond.classes_ if c.lower() != "span users not found"]


# Text cleaning function

def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    return text


# Recommender function

def recommend_drug(condition, feeling):
    input_text = clean_text(f"{condition} {feeling}")
    sentiment = TextBlob(input_text).sentiment.polarity
    review_length = len(input_text)
    word_count = len(input_text.split())
    # Encode condition directly — dropdown ensures valid input
    cond_enc = le_cond.transform([condition])[0]
    # Fixed rating = 7.0, Count_of_Reviews = 100
    num_df = pd.DataFrame([[7.0, 100, review_length, word_count, sentiment, cond_enc]],
                          columns=['User_Rating', 'Count_of_Reviews', 'review_length',
                                   'word_count', 'sentiment', 'cond_enc'])
    X_num = scaler.transform(num_df)
    X_text = tfidf.transform([input_text])
    X_combined = hstack([X_text, X_num])

    probs = model.predict_proba(X_combined)[0]
    top3_idx = np.argsort(probs)[-3:][::-1]
    top3_drugs = le_drug.inverse_transform(top3_idx)
    top3_probs = probs[top3_idx]
    return list(zip(top3_drugs, top3_probs))


# GUI Setup

def on_recommend():
    condition = condition_var.get()
    feeling = feeling_text.get("1.0", tk.END).strip()

    if not condition:
        messagebox.showwarning("Input Required", "Please select a medical condition.")
        return
    if not feeling:
        messagebox.showwarning("Input Required", "Please describe your symptoms or feelings.")
        return

    results = recommend_drug(condition, feeling)
    output_text.delete("1.0", tk.END)
    output_text.insert(tk.END, f"Recommended Drugs for {condition}:\n\n")
    for drug, conf in results:
        output_text.insert(tk.END, f"💊 {drug} — Confidence: {conf*100:.2f}%\n")


# Main Window

root = tk.Tk()
root.title("Smart Drug Recommender")
# Condition dropdown
tk.Label(root, text="Select your medical condition:").pack(pady=5)
condition_var = tk.StringVar()
condition_dropdown = ttk.Combobox(root, textvariable=condition_var, values=sorted(valid_conditions), state="readonly")
condition_dropdown.pack(pady=5)
condition_dropdown.current(0)
# Feeling input
tk.Label(root, text="Describe your current symptoms or feelings:").pack(pady=5)
feeling_text = tk.Text(root, height=5, width=50)
feeling_text.pack(pady=5)
# Recommend button
tk.Button(root, text="🔍 Recommend Drug", command=on_recommend).pack(pady=10)
# Output area
output_text = tk.Text(root, height=10, width=50)
output_text.pack(pady=5)

root.mainloop()