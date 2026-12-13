import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

# Kelembaban tanah 15-80%, suhu berkorelasi negatif dengan kelembaban
kelembaban = np.random.uniform(15, 80, n)
suhu = 36 - 0.12 * kelembaban + np.random.normal(0, 1.5, n)

# Aturan label (SIMULASI): butuh irigasi jika tanah kering,
# atau agak kering tetapi udara panas
butuh = ((kelembaban < 40) | ((kelembaban < 50) & (suhu > 31))).astype(int)

# Noise label 8% agar tidak terlalu sempurna
acak = np.random.rand(n) < 0.08
butuh[acak] = 1 - butuh[acak]

data = pd.DataFrame({
    "kelembaban_tanah": kelembaban.round(1),
    "suhu": suhu.round(1),
    "kebutuhan_irigasi": butuh
})

data.to_csv("dataset/data_irigasi_besar.csv", index=False)
print(data.head())
print("\nJumlah per kelas:")
print(data["kebutuhan_irigasi"].value_counts())