import joblib
import pandas as pd

# Memuat model yang sudah dilatih
model = joblib.load("model/model_irigasi.pkl")

print("===== PREDIKSI KEBUTUHAN IRIGASI CABAI =====")
kelembaban = float(input("Masukkan kelembaban tanah (%): "))
suhu = float(input("Masukkan suhu udara (°C): "))

# Format data sama seperti saat training
data_baru = pd.DataFrame(
    [[kelembaban, suhu]],
    columns=["kelembaban_tanah", "suhu"]
)

hasil = model.predict(data_baru)[0]
probabilitas = model.predict_proba(data_baru)[0]

print("\n===== HASIL =====")
if hasil == 1:
    print("Tanaman MEMBUTUHKAN irigasi")
else:
    print("Tanaman TIDAK membutuhkan irigasi")

print(f"Keyakinan model: {max(probabilitas) * 100:.1f}%")