📄 SMS Spam Classifier — Project Documentation
1. Overview
This project is a binary text classification task that predicts whether an SMS message is spam or ham (not spam).
We used the SMS Spam Collection Dataset from Kaggle, which contains over 5,500 labeled messages.

2. Machine Learning Concepts Involved
2.1 Problem Type
Supervised Learning: The model learns from labeled examples (ham or spam).

Binary Classification: Two possible outcomes.

Text Classification: Natural Language Processing (NLP) for categorizing text.

2.2 Workflow Steps
Data Cleaning

Removed extra columns.

Standardized text (lowercasing, removing stopwords/punctuation).

Feature Extraction

Converted text → numerical features using Bag-of-Words (CountVectorizer).

This represents each message as a vector of word counts.

Model Training

Used Multinomial Naive Bayes — works well for word count features.

Model Evaluation

Metrics: Accuracy, Precision, Recall, F1-score.

Achieved ~98% accuracy on test data.

Model Saving

Stored both the trained vectorizer and classifier using joblib.

Prediction

Can classify new messages instantly without retraining.

3. Algorithm Used: Multinomial Naive Bayes
Why Naive Bayes?
Simple, fast, and effective for text data.

Assumes feature independence (words occur independently given the class label).

Performs well when features are word frequencies or counts.

How it works (in short):
Calculates the probability of a message being spam or ham based on the words it contains.

Uses Bayes’ Theorem:

𝑃
(
Class
∣
Words
)
∝
𝑃
(
Class
)
×
𝑃
(
Words
∣
Class
)
P(Class∣Words)∝P(Class)×P(Words∣Class)
Picks the class with the highest probability.

4. Evaluation Metrics
Accuracy: 98% — proportion of correctly classified messages.

Precision: How many predicted spams were actually spam.

Recall: How many actual spams were correctly detected.

F1-score: Harmonic mean of precision and recall.

5. Future Improvements
Try TfidfVectorizer for better handling of common words.

Compare with Logistic Regression or Support Vector Machines.

Deploy using FastAPI for API-based predictions.

Expand to multi-language datasets.