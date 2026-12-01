# Klasifikasi Kelas Harga Smartphone Berdasarkan Spesifikasi Menggunakan Hybrid GA-Random Forest

Proyek Tugas Besar Kecerdasan Buatan dengan arsitektur **Offline Compute – Static JSON Bridge** (`Python Scikit-Learn -> JSON -> Vanilla HTML5/CSS3/JS` tanpa server *back-end*).

## Ringkasan Hasil Eksperimen
- **Dataset:** Kaggle Mobile Price Classification (`2.000` sampel, `20` fitur spesifikasi, `4` kelas harga seimbang, *Stratified Split* 80:20).
- **Reduksi Dimensi oleh Genetic Algorithm:** Dari **20 fitur** menjadi **9 fitur terpilih** (**reduksi 55.0%**).
- **Peningkatan Akurasi Uji (400 sampel):**
  - **Baseline Random Forest (20 Fitur):** `88.00%`
  - **Hybrid GA-Random Forest (9 Fitur):** **`91.50%`** (**`+3.50%`** lebih akurat dengan fitur lebih ringkas).

## Struktur Proyek
```text
tubes-ai-mobile-price/
├── dataset/
│   └── train.csv                  # Dataset Mobile Price Classification (2000 x 21)
├── python_engine/
│   ├── 01_eksplorasi_data.py      # Audit kualitas data, korelasi Pearson & grafik EDA
│   ├── 02_baseline_rf.py          # Pemodelan Baseline Random Forest (20 fitur penuh)
│   └── 03_hybrid_ga_rf.py         # Hybrid GA-RF + ekspor grafik & jembatan data_hasil.json
├── web_frontend/
│   ├── assets/                    # Grafik publikasi beresolusi 300 DPI (PNG)
│   ├── index.html                 # Antarmuka dashboard evaluasi & simulator 2 tab
│   ├── style.css                  # Desain responsif CSS3 murni
│   ├── app.js                     # Visualisasi Chart.js & inferensi pohon keputusan di browser
│   └── data_hasil.json            # Static JSON Bridge (metrik, riwayat GA, 40 sampel & 25 pohon RF)
└── requirements.txt
```

## Cara Menjalankan di Lokal (Windows)

```powershell
# 1. Buat & aktifkan virtual environment
python -m venv venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Jalankan pipeline komputasi Python (opsional bila ingin melatih ulang)
python .\python_engine\01_eksplorasi_data.py
python .\python_engine\02_baseline_rf.py
python .\python_engine\03_hybrid_ga_rf.py

# 3. Jalankan Web Front-End
python -m http.server 5500 --directory web_frontend
```
Kemudian buka **http://localhost:5500** di browser (atau klik kanan `web_frontend/index.html` &rarr; **Open with Live Server** di VS Code).
