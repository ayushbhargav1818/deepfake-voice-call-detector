"""Streamlit dashboard.

Local mode (default): runs the model on your laptop.
Cloud mode: set API_URL to your API Gateway endpoint and it calls AWS instead.

Run:  streamlit run frontend/app.py
"""
import base64
import os
import sys
import tempfile

import matplotlib.pyplot as plt
import requests
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

API_URL = os.environ.get("API_URL")  # e.g. https://xxxx.execute-api.<region>.amazonaws.com/predict

st.set_page_config(page_title="Deepfake Voice Call Detector", page_icon="🎙️")
st.title("🎙️ Deepfake Voice Call Detector")
st.caption("Upload a call recording or voice note to check whether the voice looks AI-generated.")

up = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "m4a"])

if up and st.button("Analyze"):
    with st.spinner("Analyzing..."):
        if API_URL:
            r = requests.post(API_URL, json={
                "audio_base64": base64.b64encode(up.getvalue()).decode(),
                "filename": up.name}, timeout=120)
            result = r.json()
        else:
            from src.predict import load_model, predict_file
            with tempfile.NamedTemporaryFile(suffix=os.path.splitext(up.name)[1], delete=False) as f:
                f.write(up.getvalue())
            result = predict_file(f.name, load_model())
            os.remove(f.name)

    if "error" in result:
        st.error(result["error"])
    else:
        risk = result["risk_score"]
        (st.error if risk >= 50 else st.success)(f"{result['verdict']} - risk score {risk}%")
        st.progress(min(int(risk), 100))
        segs = result["segments"]
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.bar([f"{s['start']}-{s['end']}s" for s in segs],
               [s["fake_probability"] for s in segs],
               color=["#d9534f" if s["fake_probability"] >= 50 else "#5cb85c" for s in segs])
        ax.axhline(50, ls="--", c="gray")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Fake probability (%)")
        ax.set_title("Suspicious segments timeline")
        st.pyplot(fig)
        st.caption("This is a risk score, not legal proof. Verify suspicious calls through another channel.")
