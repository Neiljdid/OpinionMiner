import streamlit as st
import requests

st.set_page_config(page_title="Sentiment Analysis Engine", page_icon="📝", layout="centered")

st.title("Text Sentiment Analysis Engine")
st.write("Classify the sentiment of your text into **Positive**, **Negative**, or **Neutral**.")

import os

# Backend API URL (configurable via environment variables for Render deployment)
API_BASE_URL = os.getenv("API_URL", "http://localhost:8000")
API_URL = f"{API_BASE_URL}/predict" if not API_BASE_URL.endswith("/predict") else API_BASE_URL

user_input = st.text_area("Enter your text below:", height=150)

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing sentiment..."):
            try:
                response = requests.post(API_URL, json={"text": user_input})
                if response.status_code == 200:
                    result = response.json()
                    sentiment = result.get("sentiment", "").lower()
                    confidence = result.get("confidence")
                    
                    if "positive" in sentiment:
                        st.success(f"### Sentiment: **Positive** 😁")
                    elif "negative" in sentiment:
                        st.error(f"### Sentiment: **Negative** 😞")
                    else:
                        st.info(f"### Sentiment: **Neutral** 😐")
                        
                    if confidence is not None:
                        st.caption(f"Confidence score: {confidence:.2%}")
                else:
                    st.error(f"Error from API (Status {response.status_code}): {response.text}")
            except requests.exceptions.ConnectionError:
                st.error("Failed to connect to the backend API. Ensure the FastAPI server is running horizontally at `localhost:8000`.")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

st.markdown("---")
st.markdown("Developed with ❤️ using Streamlit, FastAPI, and Scikit-Learn.")
