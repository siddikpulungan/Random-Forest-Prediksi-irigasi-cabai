import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import TimeSeriesSplit

data = pd.read_csv("dataset/data_uji_waktu.csv", parse_dates=["waktu"])
data = data.dropna(subset=["kelembaban_tanah", "suhu", "kebutuhan_irigasi"])
data = data.sort_values("waktu").reset_index(drop=True)
data["kebutuhan_irigasi"] = data["kebutuhan_irigasi"].astype(int)

fitur = ["kelembaban_tanah", "suhu"]
potong = int(len(data) * 0.8)
train, test = data.iloc[:potong], data.iloc[potong:]
y_uji = test["kebutuhan_irigasi"]

print("Distribusi label - latih:", train["kebutuhan_irigasi"].value_counts().to_dict())
print("Distribusi label - uji  :", y_uji.value_counts().to_dict())
print(f"Baseline 'selalu tidak butuh': {(y_uji == 0).mean():.3f}\n")

model = RandomForestClassifier(
    n_estimators=100, max_depth=5, min_samples_leaf=5,
    class_weight="balanced", random_state=42
)
model.fit(train[fitur], train["kebutuhan_irigasi"])
proba = model.predict_proba(test[fitur])[:, 1]

print(f"{'Ambang':>7} {'Akurasi':>8} {'Precision':>10} {'Recall':>7} {'F1':>6}")
for ambang in [0.2, 0.3, 0.4, 0.5, 0.6]:
    pred = (proba >= ambang).astype(int)
    print(f"{ambang:7.1f} {accuracy_score(y_uji, pred):8.3f} "
          f"{precision_score(y_uji, pred, zero_division=0):10.3f} "
          f"{recall_score(y_uji, pred):7.3f} {f1_score(y_uji, pred):6.3f}")

pred = (proba >= 0.4).astype(int)
print("\nConfusion matrix (ambang 0.4):")
print(confusion_matrix(y_uji, pred))

# Validasi silang berbasis waktu: selalu melatih pada masa lalu, menguji masa depan
print("\n=== TimeSeriesSplit (5 lipatan) ===")
f1_cv = []
for tr, te in TimeSeriesSplit(n_splits=5).split(data):
    m = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=5,
                               class_weight="balanced", random_state=42)
    m.fit(data.iloc[tr][fitur], data.iloc[tr]["kebutuhan_irigasi"])
    p = m.predict(data.iloc[te][fitur])
    f1_cv.append(f1_score(data.iloc[te]["kebutuhan_irigasi"], p))
print("F1 tiap lipatan:", [round(x, 3) for x in f1_cv])
print(f"Rata-rata F1: {sum(f1_cv)/len(f1_cv):.3f}")