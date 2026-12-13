import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

HARI = 21
PER_HARI = 144                      # interval 10 menit
n = HARI * PER_HARI
waktu = pd.date_range("2026-12-01 00:00", periods=n, freq="10min")
jam = waktu.hour + waktu.minute / 60
hari_ke = np.arange(n) // PER_HARI

# Faktor per hari: selisih suhu, hari hujan, ambang kebutuhan tanaman
selisih_suhu = rng.normal(0, 1.2, HARI)
hari_hujan = rng.random(HARI) < 0.25
ambang_hari = 42 + rng.normal(0, 3, HARI)

# Suhu: siklus harian, puncak sekitar jam 14
suhu_asli = 27 + 6 * np.sin((jam - 8) / 24 * 2 * np.pi)
suhu_asli = suhu_asli + selisih_suhu[hari_ke] + rng.normal(0, 0.4, n)
hujan_jam = hari_hujan[hari_ke] & (jam >= 14) & (jam < 16)
suhu_asli = suhu_asli - 3 * hujan_jam

# Kelembaban tanah sebenarnya (tidak terlihat sensor)
lembab = 65.0
nyata = np.zeros(n)
for i in range(n):
    lembab -= 0.03 + 0.015 * max(suhu_asli[i] - 24, 0) + rng.normal(0, 0.01)
    if hujan_jam[i]:
        lembab += rng.uniform(0.8, 1.6)
    if lembab < 36 + rng.normal(0, 2):      # petani menyiram
        lembab += rng.uniform(15, 22)
    lembab = min(max(lembab, 10), 90)
    nyata[i] = lembab

# Pembacaan sensor = nilai asli + noise
kelembaban = (nyata + rng.normal(0, 1.0, n)).round(1)
suhu = (suhu_asli + rng.normal(0, 0.3, n)).round(1)
suhu = pd.Series(suhu)
suhu[rng.random(n) < 0.01] = np.nan         # DHT22 gagal baca

# Label hanya tiap jam, berdasarkan kondisi sebenarnya + kesalahan pengamat 5%
ambang = ambang_hari[hari_ke] + 0.6 * np.maximum(suhu_asli - 30, 0)
label = (nyata < ambang).astype(float)
flip = rng.random(n) < 0.05
label[flip] = 1 - label[flip]
label[waktu.minute != 0] = np.nan

data = pd.DataFrame({
    "waktu": waktu,
    "kelembaban_tanah": kelembaban,
    "suhu": suhu,
    "kebutuhan_irigasi": pd.Series(label).astype("Int64"),
})
data.to_csv("dataset/data_uji_waktu.csv", index=False)

print(data.head(8))
print("\nTotal baris:", len(data))
print("Baris berlabel:", data["kebutuhan_irigasi"].notna().sum())
print("Suhu kosong:", data["suhu"].isna().sum())
print(data["kebutuhan_irigasi"].value_counts())