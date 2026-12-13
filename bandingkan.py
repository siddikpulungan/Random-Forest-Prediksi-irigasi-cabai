import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin

data = pd.read_csv("dataset/data_irigasi_besar.csv")
X = data[["kelembaban_tanah", "suhu"]]
y = data["kebutuhan_irigasi"]


class AturanAmbang(BaseEstimator, ClassifierMixin):
    """Pembanding sederhana: siram jika kelembaban di bawah ambang."""
    def __init__(self, ambang=40):
        self.ambang = ambang

    def fit(self, X, y):
        self.classes_ = sorted(set(y))
        return self

    def predict(self, X):
        return (X["kelembaban_tanah"] < self.ambang).astype(int)


kandidat = {
    "Aturan ambang (<40%)": AturanAmbang(40),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "Decision Tree (depth 5)": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("===== PERBANDINGAN MODEL (5-fold cross-validation) =====\n")
print(f"{'Model':28s} {'Akurasi':>8s} {'Std':>7s} {'F1':>7s}")
for nama, m in kandidat.items():
    akurasi = cross_val_score(m, X, y, cv=cv, scoring="accuracy")
    f1 = cross_val_score(m, X, y, cv=cv, scoring="f1")
    print(f"{nama:28s} {akurasi.mean():8.3f} {akurasi.std():7.3f} {f1.mean():7.3f}")