print("Projet IMDB chargé")
import os

path = "aclImdb/train/pos"

print("Nombre de fichiers :", len(os.listdir(path)))

import pandas as pd
import os

reviews = []
labels = []

for label in ["pos", "neg"]:

    folder = f"aclImdb/train/{label}"

    for file in os.listdir(folder):

        with open(
            os.path.join(folder, file),
            encoding="utf-8"
        ) as f:

            reviews.append(f.read())

            labels.append(
                1 if label == "pos" else 0
            )

df = pd.DataFrame({
    "review": reviews,
    "sentiment": labels
})

print(df.head())
import os

path = "aclImdb/train/pos"

print(len(os.listdir(path)))
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df["review"] = df["review"].apply(clean_text)

print(df["review"].head())
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=10000)

X = vectorizer.fit_transform(df["review"])

y = df["sentiment"]

print(X.shape)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()

model.fit(X_train, y_train)
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

predictions = model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, predictions))

print(classification_report(
    y_test,
    predictions
))
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

review = """
This movie was amazing. The acting was excellent and the story was fantastic.
"""

result = classifier(review)

print(result)