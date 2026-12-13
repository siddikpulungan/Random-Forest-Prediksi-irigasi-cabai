import time
import random
import joblib
import pandas as pd

model = joblib.load("model/model_irigasi.pkl")

# Parameter keamanan (satuan: langkah simulasi, 1 langkah = 1 detik)
DURASI_POMPA = 3        # pompa menyala maksimal 3 langkah
JEDA_MINIMAL = 8        # jeda setelah pompa mati sebelum boleh menyala lagi
BATAS_BASAH = 70.0      # di atas ini pompa dipaksa mati

kelembaban = 60.0
pompa_sisa = 0          # sisa langkah pompa menyala
cooldown = 0            # sisa langkah jeda

print("===== SIMULATOR IRIGASI DENGAN PENGAMAN =====")
print("Tekan Ctrl + C untuk berhenti\n")

try:
    while True:
        # Tanah mengering perlahan
        kelembaban -= random.uniform(0.5, 2.0)

        # Air meresap bertahap saat pompa menyala
        if pompa_sisa > 0:
            kelembaban += random.uniform(4, 7)
            pompa_sisa -= 1

        kelembaban = max(10, min(kelembaban, 85))
        suhu = 36 - 0.12 * kelembaban + random.gauss(0, 1.0)

        data = pd.DataFrame([[kelembaban, suhu]],
                            columns=["kelembaban_tanah", "suhu"])
        prediksi = model.predict(data)[0]

        # Keputusan dengan pengaman
        if kelembaban >= BATAS_BASAH:
            pompa_sisa = 0
            alasan = "tanah sudah basah"
        elif pompa_sisa > 0:
            alasan = "sedang menyiram"
        elif cooldown > 0:
            alasan = f"jeda ({cooldown})"
        elif prediksi == 1:
            pompa_sisa = DURASI_POMPA
            cooldown = DURASI_POMPA + JEDA_MINIMAL
            alasan = "model: butuh irigasi"
        else:
            alasan = "model: tidak butuh"

        if cooldown > 0:
            cooldown -= 1

        status = "POMPA NYALA" if pompa_sisa > 0 else "pompa mati"
        print(f"Tanah: {kelembaban:5.1f}% | Suhu: {suhu:4.1f}°C | "
              f"Model: {prediksi} | {status:11s} | {alasan}")

        time.sleep(1)

except KeyboardInterrupt:
    print("\nSimulator dihentikan.")