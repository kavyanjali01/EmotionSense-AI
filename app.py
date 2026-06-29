import streamlit as st
import joblib
import re
import pandas as pd

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="EmotionSense AI",
    page_icon="🧠",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------

model = joblib.load("model/emotion_model.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

# ---------------- TITLE ----------------

st.title("🧠 EmotionSense AI")

st.markdown("""
### Detect emotions from text using NLP and Machine Learning

Type any sentence below and let AI identify the emotion.
""")

# ---------------- INPUT ----------------

user_text = st.text_area(
    "✍ Enter your text",
    placeholder="Example: I got selected for my dream internship today!"
)

# ---------------- BUTTON ----------------

if st.button("🚀 Detect Emotion"):

    if user_text.strip() == "":
        st.warning("⚠ Please enter some text.")

    else:

        # Clean text
        cleaned_text = user_text.lower()
        cleaned_text = re.sub(r'[^a-zA-Z\s]', '', cleaned_text)

        # TF-IDF Transformation
        vector = tfidf.transform([cleaned_text])

        # Prediction
        prediction = model.predict(vector)
        probability = model.predict_proba(vector)

        emotion = prediction[0]
        confidence = probability.max() * 100

        # Emojis
        emoji = {
            "joy": "😊",
            "sadness": "😢",
            "anger": "😠",
            "fear": "😨",
            "love": "❤️",
            "surprise": "😲"
        }

        # ---------------- RESULT ----------------

        st.success(f"""
## 🎉 Emotion Detected

### {emoji.get(emotion, "🙂")} {emotion.capitalize()}

🎯 **Confidence:** {confidence:.2f}%
""")

        # ---------------- AI INSIGHT ----------------

        insights = {
            "joy": "The text expresses happiness, excitement and positivity.",
            "sadness": "The text reflects disappointment, grief or sadness.",
            "anger": "The text indicates frustration or anger.",
            "fear": "The text shows anxiety, nervousness or fear.",
            "love": "The text expresses affection and care.",
            "surprise": "The text reflects surprise or amazement."
        }

        st.info(f"💡 **AI Insight**\n\n{insights.get(emotion)}")

        # ---------------- PROBABILITY CHART ----------------

        labels = model.classes_
        scores = probability[0] * 100

        chart = pd.DataFrame({
            "Emotion": labels,
            "Probability": scores
        })

        chart = chart.sort_values(
            by="Probability",
            ascending=False
        )

        st.subheader("📊 Prediction Probabilities")
        st.bar_chart(chart.set_index("Emotion"))

        # ---------------- TOP 3 ----------------

        st.subheader("🏆 Top 3 Predictions")

        medals = ["🥇", "🥈", "🥉"]

        for i in range(min(3, len(chart))):
            st.markdown(
                f"{medals[i]} **{chart.iloc[i]['Emotion'].capitalize()}** — **{chart.iloc[i]['Probability']:.2f}%**"
            )

# ---------------- EXAMPLES ----------------

st.markdown("---")
st.markdown("### ✨ Try these examples")

st.code("😊 I got selected for my dream internship.")
st.code("😢 I miss my best friend.")
st.code("😠 I hate being ignored.")
st.code("😨 I am scared of tomorrow's exam.")
st.code("❤️ I love spending time with my family.")

# ---------------- FOOTER ----------------

st.markdown("---")
st.caption("🧠 EmotionSense AI | Built using NLP, TF-IDF, Logistic Regression & Streamlit")