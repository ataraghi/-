
import pandas as pd
import re
import html

# 1. خواندن دیتاست
df = pd.read_csv("IMDB Dataset.csv")

print(" number of first data :", len(df))

# 2. حذف داده‌های تکراری
df = df.drop_duplicates()

# 3. پاک‌سازی متن نظرات
def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r'<[^>]+>', ' ', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df["review"] = df["review"].apply(clean_text)

# 4. بررسی داده‌های خالی
df = df.dropna(subset=["review", "sentiment"])

# 5. ذخیره دیتاست پاک‌سازی‌شده
df.to_csv("cleaned_IMDB.csv", index=False, encoding="utf-8-sig")

# 6. نمایش نتیجه
print("  number of data after cleaning  :", len(df))
print("\n disturbing of sense:")
print(df["sentiment"].value_counts())

print("\n cleaning is done  .")
