import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer

true=pd.read_csv('True.csv')
fake=pd.read_csv('Fake.csv')

fake['label'] = 0
true['label'] = 1

data = pd.concat([true, fake], axis=0)

data=data.dropna()

X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.4f}')

print("\nModel Accuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=['Fake', 'True']))

with open('model.pkl', 'wb') as f:
    import pickle
    pickle.dump(model, f)

with open('vectorizer.pkl', 'wb') as f:
    import pickle
    pickle.dump(vectorizer, f)

print("Model and vectorizer saved successfully.")