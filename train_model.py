import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# ===== 1. MEMBACA DATASET =====
data = pd.read_csv("dataset/data_irigasi.csv")

print("===== DATASET IRIGASI TANAMAN CABAI =====")
print(data)

print("\n===== INFORMASI DATASET =====")
data.info()

print("\n===== STATISTIK DATASET =====")
print(data.describe())

print("\n===== PEMERIKSAAN DATA KOSONG =====")
print(data.isnull().sum())

print("\n===== JUMLAH KEBUTUHAN IRIGASI =====")
print(data["kebutuhan_irigasi"].value_counts())

# ===== 2. MEMBAGI DATA TRAINING DAN TESTING =====
X = data[["kelembaban_tanah", "suhu"]]
y = data["kebutuhan_irigasi"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n===== PEMBAGIAN DATASET =====")
print("Jumlah seluruh data:", len(data))
print("Data Training:", len(X_train))
print("Data Testing:", len(X_test))

print("\n===== DATA TRAINING =====")
print(X_train)

print("\n===== DATA TESTING =====")
print(X_test)

# ===== 3. MELATIH MODEL RANDOM FOREST =====
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ===== 4. EVALUASI MODEL =====
y_pred = model.predict(X_test)

print("\n===== HASIL EVALUASI MODEL =====")
print("Akurasi:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred))

print("\n===== KEPENTINGAN FITUR =====")
for nama, nilai in zip(X.columns, model.feature_importances_):
    print(f"{nama}: {nilai:.4f}")

# ===== 5. MENYIMPAN MODEL =====
joblib.dump(model, "model/model_irigasi.pkl")
print("\nModel berhasil disimpan di model/model_irigasi.pkl")