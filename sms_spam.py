import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib

# 1) Load and clean data
df = pd.read_csv("spam.csv", encoding="latin-1")[['v1', 'v2']]
df.columns = ['label', 'message']

# 2) Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)

# 3) Feature extraction
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4) Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 5) Evaluate
predictions = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, predictions))

# 6) Save model + vectorizer
joblib.dump(vectorizer, "vectorizer.joblib")
joblib.dump(model, "spam_model.joblib")
print("Model and vectorizer saved.")

# 7) Test function
def test_message(msg):
    X = vectorizer.transform([msg])
    prediction = model.predict(X)[0]
    print(f"Message: {msg}")
    print(f"Prediction: {prediction}\n")

# 8) Predefined examples
test_message("Congratulations! You've won a $1000 Walmart gift card. Click here to claim now.")
test_message("Hey, are we still on for dinner tonight?")

# 9) Manual input loop
while True:
    msg = input("Enter a message to classify (or 'quit' to exit): ")
    if msg.lower() == 'quit':
        break
    test_message(msg)
