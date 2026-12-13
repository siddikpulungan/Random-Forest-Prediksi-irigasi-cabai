import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# Membaca dataset dan model
data = pd.read_csv("dataset/data_irigasi.csv")
model = joblib.load("model/model_irigasi.pkl")

# ===== GRAFIK 1: SEBARAN DATA =====
plt.figure(figsize=(7, 5))
butuh = data[data["kebutuhan_irigasi"] == 1]
tidak = data[data["kebutuhan_irigasi"] == 0]

plt.scatter(butuh["kelembaban_tanah"], butuh["suhu"],
            color="red", label="Butuh irigasi (1)")
plt.scatter(tidak["kelembaban_tanah"], tidak["suhu"],
            color="green", label="Tidak butuh (0)")

plt.xlabel("Kelembaban tanah (%)")
plt.ylabel("Suhu udara (°C)")
plt.title("Sebaran Data Irigasi Tanaman Cabai")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("grafik/sebaran_data.png", dpi=150, bbox_inches="tight")
plt.close()

# ===== GRAFIK 2: BATAS KEPUTUSAN MODEL =====
xx, yy = np.meshgrid(
    np.linspace(10, 80, 200),
    np.linspace(24, 38, 200)
)
grid = pd.DataFrame(
    np.c_[xx.ravel(), yy.ravel()],
    columns=["kelembaban_tanah", "suhu"]
)
zz = model.predict(grid).reshape(xx.shape)

plt.figure(figsize=(7, 5))
plt.contourf(xx, yy, zz, alpha=0.25, cmap="RdYlGn_r")
plt.scatter(butuh["kelembaban_tanah"], butuh["suhu"], color="red", label="Butuh irigasi (1)")
plt.scatter(tidak["kelembaban_tanah"], tidak["suhu"], color="green", label="Tidak butuh (0)")

plt.xlabel("Kelembaban tanah (%)")
plt.ylabel("Suhu udara (°C)")
plt.title("Batas Keputusan Random Forest")
plt.legend()
plt.savefig("grafik/batas_keputusan.png", dpi=150, bbox_inches="tight")
plt.close()

# ===== GRAFIK 3: KEPENTINGAN FITUR =====
fitur = ["kelembaban_tanah", "suhu"]
plt.figure(figsize=(6, 4))
plt.bar(fitur, model.feature_importances_, color=["steelblue", "orange"])
plt.ylabel("Tingkat kepentingan")
plt.title("Kepentingan Fitur Random Forest")
plt.savefig("grafik/kepentingan_fitur.png", dpi=150, bbox_inches="tight")
plt.close()

print("Tiga grafik berhasil disimpan di folder grafik/")