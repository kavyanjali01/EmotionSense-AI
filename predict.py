import joblib
import re

# Load the trained model
model = joblib.load("model/emotion_model.pkl")

# Load the TF-IDF vectorizer
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

# Take input from the user
user_text = input("Enter a sentence: ")

# Convert to lowercase
user_text = user_text.lower()

# Remove punctuation
user_text = re.sub(r'[^a-zA-Z\s]', '', user_text)

# Convert text into TF-IDF
user_vector = tfidf.transform([user_text])

# Predict emotion
prediction = model.predict(user_vector)

print("Predicted Emotion:", prediction[0])