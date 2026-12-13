# PREDIKSI KEBUTUHAN IRIGASI PADA TANAMAN CABAI BERBASIS INTERNET OF THINGS (IoT) DENGAN MEMANFAATKAN PARAMETER KELEMBABAN TANAH DAN SUHU MENGGUNAKAN METODE RANDOM FOREST 

Proyek : memprediksi kebutuhan irigasi cabai dari kelembaban tanah dan suhu udara.

## Status
- [x] Pipeline machine learning  (diuji dengan data simulasi)
- [x] Simulator pompa dengan pengaman
- [x] Program pencatat data serial (`logger.py`)
- [ ] Perakitan perangkat keras (ESP32, sensor tanah, DHT22, relay, pompa)
- [ ] Pengumpulan dan pelabelan data nyata
- [ ] Pelatihan ulang dan evaluasi dengan data nyata
- [ ] Pengujian lapangan
## PENTING
File `data_irigasi.csv`, `data_irigasi_besar.csv`, dan `data_uji_waktu.csv` adalah **data simulasi** untuk menguji alur kerja. Bukan data penelitian, dan angka akurasinya tidak boleh dipakai sebagai hasil penelitian.

## Cara menjalankan
pip install -r requirements.txt
python buat_dataset.py
python tuning.py
python prediksi.py
python simulator_aman.py

## Struktur file
| File | Fungsi |
|---|---|
| `buat_dataset.py` | Membuat dataset simulasi 1000 baris |
| `buat_data_uji.py` | Membuat data uji deret waktu 21 hari |
| `train_model.py` | Pelatihan dasar pada dataset kecil |
| `evaluasi.py` | Evaluasi dengan cross-validation |
| `bandingkan.py` | Perbandingan Random Forest dengan model lain |
| `tuning.py` | Penyetelan hiperparameter dan penyimpanan model |
| `uji_alur.py` | Uji alur dengan pembagian berdasarkan waktu |
| `prediksi.py` | Prediksi dari input manual |
| `simulator_aman.py` | Simulasi pompa dengan pengaman |
| `logger.py` | Pencatat data serial dari ESP32 ke CSV |
| `grafik.py` | Membuat grafik analisis |

## Catatan
Model hanya memberi rekomendasi. Aturan keselamatan pompa (durasi maksimum, jeda, batas kelembaban) ditangani oleh kode pengendali, bukan oleh model.