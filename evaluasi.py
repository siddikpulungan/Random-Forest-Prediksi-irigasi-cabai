import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv("dataset/data_irigasi_besar.csv")
X = data[["kelembaban_tanah", "suhu"]]
y = data["kebutuhan_irigasi"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Data training:", len(X_train), "| Data testing:", len(X_test))
print("Akurasi testing:", round(accuracy_score(y_test, y_pred), 4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred))

# Cross-validation 5 lipatan
skor = cross_val_score(model, X, y, cv=5)
print("Skor tiap lipatan:", skor.round(3))
print(f"Rata-rata: {skor.mean():.3f} (+/- {skor.std():.3f})")

joblib.dump(model, "model/model_irigasi.pkl")
print("\nModel diperbarui di model/model_irigasi.pkl")