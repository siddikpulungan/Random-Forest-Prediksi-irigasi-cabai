# Prediksi Kebutuhan Irigasi Tanaman Cabai (Random Forest + ESP32)

Proyek tugas akhir: memprediksi kebutuhan irigasi cabai dari kelembaban tanah dan suhu udara.

## Status
- Pipeline machine learning: selesai (diuji dengan data simulasi)
- Perangkat keras dan data nyata: belum

## PENTING
File data_irigasi*.csv dan data_uji_waktu.csv adalah data simulasi untuk menguji
alur kerja. Bukan data penelitian, dan angka akurasinya tidak boleh dipakai sebagai
hasil penelitian.

## Cara menjalankan
pip install -r requirements.txt
python buat_dataset.py
python tuning.py
python prediksi.py
python simulator_aman.py