import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

data = {
    "review": [
        "Amazing movie",
        "Loved it",
        "Best film",
        "Bad movie",
        "Worst acting",
        "Waste of time"
    ],
    "sentiment": [
        "Positive",
        "Positive",
        "Positive",
        "Negative",
        "Negative",
        "Negative"
    ]
}

df = pd.DataFrame(data)

cv = CountVectorizer()
X = cv.fit_transform(df["review"])

model = MultinomialNB()
model.fit(X, df["sentiment"])

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(cv, open("vectorizer.pkl", "wb"))

print("Model Created Successfully")