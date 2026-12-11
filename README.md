# YOLO - Deteksi Kerusakan Kemasan Botol

Dataset COCO yang diunggah sudah dikonversi ke format YOLO detection.

## Kelas
- 0: Damaged_Cap (tutup rusak)
- 1: Damaged_Label (label rusak)
- 2: Dented (penyok)
- 3: Normal

Catatan: kategori COCO `Deteksi-Kerusakan-Kemasan-Botol` tidak memiliki anotasi objek pada file ini, jadi tidak dimasukkan sebagai kelas. Empat kelas di atas memiliki bounding box.

## 1. Persiapan
1. Ekstrak `yolo_botol_project.zip`.
2. Buka folder `yolo_botol_project` melalui VS Code.
3. Pastikan Python 3.10 atau 3.11 terpasang.
4. Buka Terminal > New Terminal.

## 2. Buat virtual environment
Windows:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```
Jika PowerShell memblokir aktivasi, jalankan terminal Command Prompt dan gunakan:
```bat
.venv\Scripts\activate.bat
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install library
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Untuk komputer dengan GPU NVIDIA, instalasi PyTorch/CUDA bisa perlu disesuaikan dengan versi driver/CUDA. Mulai dahulu dengan instalasi standar di atas.

## 4. Training
Pastikan terminal berada di folder project (folder yang berisi `train.py`), lalu:
```bash
python train.py
```
Sebelum training, skrip membuat tiga varian foto untuk setiap gambar train (asli + tiga augmentasi = 4x). Variasi meliputi pencahayaan/kontras, warna, blur, dan noise; label bounding box tetap sama. Data validasi dan test tetap memakai gambar asli. Dataset hasil augmentasi tersimpan di `runs/augmentation/` dan tidak mengubah dataset sumber.

Training pertama kali akan mengunduh bobot awal `yolo11n.pt`, sehingga perlu internet. Hasil training tersimpan di:
`runs/detect/botol/weights/best.pt`

Jika memori komputer terbatas, ubah `batch=8` menjadi `batch=4` atau `batch=2` di `train.py`. Jika tidak ada GPU, training dapat berlangsung lebih lama.

## 5. Uji gambar
Simpan gambar uji di folder project, lalu jalankan:
```bash
python predict.py --source "contoh_botol.jpg"
```
Ganti `contoh_botol.jpg` dengan lokasi file gambar. Hasil dengan bounding box disimpan di folder `runs/detect/predict/`.

## 6. Uji webcam
Deteksi terus-menerus secara real time:
```bash
python predict.py --source iriun
```
Jika indeks perangkat Iriun bukan `1`, pilih indeks yang sesuai, misalnya `--camera-index 0`.

Untuk mengambil satu foto dari webcam lalu mendeteksinya:
```bash
python predict.py --source iriun --mode foto
```
Tekan `spasi` untuk mengambil foto dan melihat hasil, `spasi` lagi untuk mengambil ulang, atau `q` untuk keluar. Foto hasil deteksi disimpan di `runs/detect/foto/`.

## 7. Mengubah parameter
- `epochs=150`: batas maksimum putaran training; early stopping dapat menghentikan lebih awal jika metrik tidak membaik.
- `imgsz=640`: ukuran input gambar.
- `conf=0.25`: ambang confidence prediksi; naikkan jika terlalu banyak deteksi yang meragukan.

## Agar hasil lebih sesuai kondisi kamera
Kedua mode webcam menggunakan bobot model yang sama. Sebelum training ulang, tambahkan foto dari kamera dan lingkungan pemakaian sebenarnya ke dataset, termasuk variasi pencahayaan, jarak, sudut, latar, serta botol normal dan rusak. Anotasi kotak dan kelas harus konsisten. Pisahkan foto/video berdasarkan sesi pengambilan, bukan membagi frame berdekatan dari video yang sama ke train dan test, agar evaluasi tidak terlalu optimistis.

Metrik validasi bukan jaminan akurasi di semua kondisi nyata. Dataset saat ini memiliki 70 gambar test, jadi hasil test masih perlu ditafsirkan hati-hati. Confidence yang tampil pada kamera adalah keyakinan model per deteksi, bukan persentase akurasi.

## Struktur folder
```text
yolo_botol_project/
├── dataset/
│   ├── images/{train,valid,test}/
│   └── labels/{train,valid,test}/
├── data.yaml
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## Penting tentang label
Konversi memakai bounding box COCO (`bbox`) ke format YOLO (class x_center y_center width height), dengan koordinat dinormalisasi terhadap ukuran gambar. Label kosong berarti gambar tersebut tidak memiliki anotasi objek pada JSON.
