
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. خواندن داده های پاکسازی شده
df = pd.read_csv("cleaned_IMDB.csv")

X = df["review"]
y = df["sentiment"]

# 2. تقسیم داده ها به آموزش و آزمایش
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("تعداد داده های آموزش:", len(X_train))
print("تعداد داده های آزمایش:", len(X_test))

# 3. تبدیل متن به اعداد با TF-IDF
tfidf = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("convert text to number is done.")

# 4. آموزش مدل اول
model1 = LogisticRegression(max_iter=1000)
model1.fit(X_train_tfidf, y_train)

pred1 = model1.predict(X_test_tfidf)

print("\nنتایج Logistic Regression:")
print("Accuracy:", accuracy_score(y_test, pred1))
print(classification_report(y_test, pred1))

# 5. آموزش مدل دوم
model2 = MultinomialNB()
model2.fit(X_train_tfidf, y_train)

pred2 = model2.predict(X_test_tfidf)

print("\nنتایج Naive Bayes:")
print("Accuracy:", accuracy_score(y_test, pred2))
print(classification_report(y_test, pred2))

print("\n second cleaning is done  .")
