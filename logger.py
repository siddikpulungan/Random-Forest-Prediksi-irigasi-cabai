import csv
import os
import sys
import time
from datetime import datetime

# ===== PENGATURAN =====
PORT = "COM3"            # ganti sesuai port ESP32 kamu
BAUDRATE = 115200
FILE_CSV = "dataset/data_nyata.csv"
MODE_UJI = "--uji" in sys.argv   # jalankan: python logger.py --uji

KOLOM = ["waktu", "kelembaban_tanah", "suhu", "kebutuhan_irigasi"]


def baca_data_palsu():
    """Meniru satu baris kiriman ESP32: 'kelembaban,suhu'."""
    import random
    kelembaban = random.uniform(20, 75)
    suhu = 36 - 0.12 * kelembaban + random.gauss(0, 1.0)
    return f"{kelembaban:.1f},{suhu:.1f}"


def parse_baris(baris):
    """Mengubah 'kelembaban,suhu' menjadi dua angka. Return None jika tidak valid."""
    try:
        bagian = baris.strip().split(",")
        if len(bagian) != 2:
            return None
        kelembaban = float(bagian[0])
        suhu = float(bagian[1])
    except ValueError:
        return None

    # Buang pembacaan yang tidak masuk akal (sensor rusak)
    if not (0 <= kelembaban <= 100) or not (0 <= suhu <= 60):
        return None
    return kelembaban, suhu


# Siapkan file CSV (tulis header jika file baru)
os.makedirs("dataset", exist_ok=True)
file_baru = not os.path.exists(FILE_CSV)
f = open(FILE_CSV, "a", newline="", encoding="utf-8")
penulis = csv.writer(f)
if file_baru:
    penulis.writerow(KOLOM)

# Buka koneksi serial (kecuali mode uji)
if not MODE_UJI:
    import serial
    ser = serial.Serial(PORT, BAUDRATE, timeout=3)
    time.sleep(2)

print("===== LOGGER DATA IRIGASI =====")
print("MODE UJI (data palsu)" if MODE_UJI else f"Membaca dari {PORT}")
print(f"Menyimpan ke {FILE_CSV}")
print("Tekan Ctrl + C untuk berhenti\n")

jumlah = 0
try:
    while True:
        if MODE_UJI:
            baris = baca_data_palsu()
            time.sleep(1)
        else:
            baris = ser.readline().decode("utf-8", errors="ignore")

        hasil = parse_baris(baris)
        if hasil is None:
            if baris.strip():
                print("Dilewati:", baris.strip())
            continue

        kelembaban, suhu = hasil
        waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Kolom label dikosongkan: diisi nanti berdasarkan pengamatan
        penulis.writerow([waktu, kelembaban, suhu, ""])
        f.flush()
        jumlah += 1
        print(f"[{jumlah}] {waktu} | Tanah: {kelembaban}% | Suhu: {suhu}°C")

except KeyboardInterrupt:
    print(f"\nLogger dihentikan. {jumlah} baris tersimpan.")
finally:
    f.close()