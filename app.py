import streamlit as st
from transformers import pipeline


# 1. Load your locally trained model
# Using st.cache_resource ensures the model loads only once
@st.cache_resource
def load_model():
    return pipeline("text-classification", model="models/final_phishing_model", tokenizer="models/final_phishing_model")


classifier = load_model()

# 2. Build the UI
st.title("🛡️ Phishing Detector")
st.write("Paste a message below to check if it's a phishing attempt.")

user_input = st.text_area("Message Content", height=150)

if st.button("Analyze Message"):
    if user_input:
        # 3. Get prediction
        result = classifier(user_input)[0]
        label = result['label']
        score = result['score']

        # 4. Display result
        if label == "LABEL_1":  # Adjust based on your model's output mapping
            st.error(f"⚠️ Warning: Phishing detected! (Confidence: {score:.2%})")
        else:
            st.success(f"✅ Safe message (Confidence: {score:.2%})")
    else:
        st.warning("Please enter a message to analyze.")