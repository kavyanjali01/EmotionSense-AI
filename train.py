import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Read the dataset
df = pd.read_csv("dataset/train.txt", sep=";", names=["text", "emotion"])

# Convert text to lowercase
df["text"] = df["text"].str.lower()

# Remove punctuation
df["text"] = df["text"].apply(lambda x: re.sub(r'[^a-zA-Z\s]', '', x))

# Create a TF-IDF object
tfidf = TfidfVectorizer()

# Convert text into numbers
X = tfidf.fit_transform(df["text"])

# Print the shape
print(X.shape)
# Labels (target values)
y = df["emotion"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
# Create the model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)
# Save the trained model
joblib.dump(model, "model/emotion_model.pkl")

# Save the TF-IDF vectorizer
joblib.dump(tfidf, "model/tfidf_vectorizer.pkl")

print("Model and Vectorizer saved successfully!")

print("Model trained successfully!")
# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy * 100:.2f}%")

print("--------------------------------")

# Take input from the user
user_text = input("Enter a sentence: ")

# Convert to lowercase
user_text = user_text.lower()

# Remove punctuation
user_text = re.sub(r'[^a-zA-Z\s]', '', user_text)

# Convert text to TF-IDF
user_vector = tfidf.transform([user_text])

# Predict emotion
prediction = model.predict(user_vector)

print("Predicted Emotion:", prediction[0])