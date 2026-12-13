import time
import random
import joblib
import pandas as pd

model = joblib.load("model/model_irigasi.pkl")

print("===== SIMULATOR SENSOR IRIGASI CABAI =====")
print("Tekan Ctrl + C untuk berhenti\n")

kelembaban = 60.0  # kondisi awal tanah

try:
    while True:
        # Tanah perlahan mengering, suhu berfluktuasi
        kelembaban -= random.uniform(0.5, 3.0)
        suhu = 36 - 0.12 * kelembaban + random.gauss(0, 1.0)

        data = pd.DataFrame(
            [[kelembaban, suhu]],
            columns=["kelembaban_tanah", "suhu"]
        )
        prediksi = model.predict(data)[0]
        yakin = max(model.predict_proba(data)[0]) * 100

        status = "POMPA NYALA" if prediksi == 1 else "pompa mati"
        print(f"Tanah: {kelembaban:5.1f}% | Suhu: {suhu:4.1f}°C | "
              f"{status} (yakin {yakin:.0f}%)")

        # Jika pompa menyala, tanah menjadi lebih basah
        if prediksi == 1:
            kelembaban += random.uniform(15, 25)

        kelembaban = max(10, min(kelembaban, 85))
        time.sleep(1)

except KeyboardInterrupt:
    print("\nSimulator dihentikan.")