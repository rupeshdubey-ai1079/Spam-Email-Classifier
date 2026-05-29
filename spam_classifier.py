import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import re
import string

# ---- Load Dataset ----
# 
# Place 'spam.csv'
df = pd.read_csv("spam.csv", encoding="latin-1")[["v1","v2"]]
df.columns = ["label","text"]
df["label_num"] = df["label"].map({"ham":0, "spam":1})

# ---- Text Preprocessing ----
def preprocess(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()

df["clean_text"] = df["text"].apply(preprocess)

# ---- TF-IDF ----
tfidf = TfidfVectorizer(max_features=3000, stop_words='english')
X = tfidf.fit_transform(df["clean_text"])
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---- Naive Bayes ----
nb = MultinomialNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)
print("=== Naive Bayes ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_nb):.4f}")
print(classification_report(y_test, y_pred_nb))

# ---- SVM ----
svm = SVC(kernel='linear')
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)
print("=== SVM ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print(classification_report(y_test, y_pred_svm))

# ---- Confusion Matrix Plot ----
cm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham','Spam'], yticklabels=['Ham','Spam'])
plt.title("SVM Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# ---- Predict New Message ----
def predict_spam(message):
    msg = preprocess(message)
    vec = tfidf.transform([msg])
    pred = svm.predict(vec)
    return "SPAM" if pred[0]==1 else "HAM"

print("\n--- Test ---")
print(predict_spam("Congratulations! You've won a free iPhone. Click here now!"))
print(predict_spam("Hey, are we still meeting tomorrow at 5?"))