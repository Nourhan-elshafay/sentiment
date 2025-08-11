import streamlit as st
import tensorflow as tf
import numpy as np
import pickle

# ===== Load Model =====
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("D:\sentiment\sentiment.h5")

# ===== Load Tokenizer =====
@st.cache_resource
def load_tokenizer():
    with open('D:\sentiment\stokenizer.pkl', "rb") as f:
        return pickle.load(f)

model = load_model()
tokenizer = load_tokenizer()

# ===== Streamlit App =====
st.title("Sentiment Analysis App")
st.write("Enter a sentence and the model will predict whether it's Positive or Negative.")

# User input
user_input = st.text_area("Write your text here:")

# Predict button
if st.button("Analyze"):
    if user_input.strip():
        # Convert text to sequence
        sequence = tokenizer.texts_to_sequences([user_input])
        padded_seq = tf.keras.preprocessing.sequence.pad_sequences(sequence, maxlen=100)

        # Get prediction
        prediction = model.predict(padded_seq)
        sentiment = "Positive 😀" if prediction[0][0] > 0.5 else "Negative 😞"

        st.success(f"**Result:** {sentiment}  \n**Score:** {prediction[0][0]:.4f}")
    else:
        st.warning("Please enter some text first.")

st.caption("Model: sentiment.h5 | Tokenizer: tokenizer.pkl")
