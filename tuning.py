import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

data = pd.read_csv("dataset/data_irigasi_besar.csv")
X = data[["kelembaban_tanah", "suhu"]]
y = data["kebutuhan_irigasi"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

parameter = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, 7, 10, None],
    "min_samples_leaf": [1, 5, 10, 20],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pencarian = GridSearchCV(
    RandomForestClassifier(random_state=42),
    parameter, cv=cv, scoring="accuracy", n_jobs=-1
)
pencarian.fit(X_train, y_train)

print("Parameter terbaik:", pencarian.best_params_)
print(f"Akurasi CV (training): {pencarian.best_score_:.3f}")

terbaik = pencarian.best_estimator_
y_pred = terbaik.predict(X_test)
print(f"Akurasi testing: {accuracy_score(y_test, y_pred):.3f}")
print(f"F1 testing: {f1_score(y_test, y_pred):.3f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

joblib.dump(terbaik, "model/model_irigasi.pkl")
print("\nModel hasil tuning disimpan di model/model_irigasi.pkl")