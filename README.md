# Nusa Citra

Pencarian visual pakaian adat Indonesia berbasis Streamlit, PyTorch, dan OpenCV. **Beranda**, **Pencarian Citra**, **Galeri Budaya**, **Evaluasi Model**, dan **Tentang** tersedia dari navigasi atas. Antarmuka menggunakan font lokal, ornamen SVG, dan foto koleksi.

## Menjalankan di Windows

Dari direktori proyek dengan Python 3.10 atau lebih baru, jalankan perintah berikut untuk instalasi baru.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Bila dependensi sudah terpasang, jalankan `streamlit run app.py` atau klik dua kali `run_dashboard.bat`. Buka [Nusa Citra](http://127.0.0.1:8501). Launcher mendahulukan Python di `.venv`. Port dapat diubah dengan `--server.port 8502`. Penggunaan CUDA memerlukan build PyTorch yang mendukung GPU setempat. CPU juga didukung.

Saat pertama kali membuka katalog, aplikasi memeriksa foto dan membuat indeks lokal `.cache/images.json` berisi ukuran, waktu modifikasi, dan SHA-256. Pemuatan berikutnya memeriksa ulang berkas yang berubah. Mulai ulang aplikasi setelah mengganti artefak. Encoder dimuat saat pertama diperlukan dan digunakan kembali. Foto unggahan diproses dalam sesi Streamlit, tanpa dikirim ke layanan model eksternal.

## Data lokal

Streamlit membaca foto dari `dataset-pakaian-adat/<folder daerah>/<foto>` dan empat berkas di `models/`. Foto dan tiga arsip NPZ harus ikut dalam commit deployment. Checkpoint `cbir_deep_best.pt` menggunakan Git LFS. Saat menyiapkan salinan lokal, pasang Git LFS dan jalankan `git lfs pull` bila checkpoint masih berupa berkas penunjuk.

| Berkas di models/ | Peran |
| --- | --- |
| cbir_hsv_glcm_lbp_hog_cache.npz | Sumber urutan baris, jalur, label, serta HSV, GLCM, LBP dan HOG |
| cbir_deep_best.pt | State dict EmbedNet dengan ConvNeXt Tiny, proyeksi 512 dimensi, BatchNorm dan ArcFace |
| cbir_deep_embeddings.npz | Vektor ConvNeXt pre (768) dan ft (512) |
| cbir_frozen_embeddings.npz | Vektor DINOv2-B dan CLIP-B16 (768) |

Gunakan cache tepercaya. Array `paths` dalam cache fitur menggunakan tipe object NumPy. Nomor baris mengikuti notebook, termasuk saat menyaring jalur tersembunyi dan berkas yang gagal dibaca. Jangan mengurutkan ulang salah satu arsip secara terpisah. Ketiga NPZ berisi 3.684 baris. Sebanyak 19 jalur tersembunyi disaring sehingga galeri lokal memuat 3.665 citra dalam 37 kategori.

Untuk gambar galeri, semua model dapat menggunakan embedding tersimpan. Unggahan JPG, PNG, atau WebP hingga 15 MB dan 32 megapiksel memakai encoder ConvNeXt fine-tuned atau fitur buatan tangan. Aplikasi memeriksa kecocokan encoder terhadap tiga baris referensi. Bila model gagal dimuat, aplikasi memberi tahu pengguna dan beralih ke Fusi fitur. Tiga encoder tambahan dapat diaktifkan dengan menempatkan bobot timm yang sesuai di folder `models/`.

- `convnext_tiny.fb_in22k_ft_in1k.safetensors`
- `vit_base_patch14_dinov2.lvd142m.safetensors`
- `vit_base_patch16_clip_224.openai.safetensors`

Pencarian membandingkan foto terhadap seluruh koleksi valid. Foto identik dan salinan yang sangat mirip disaring dengan hash berkas dan selisih warna absolut rata-rata di bawah 3 pada pratinjau 32 × 32. Skor menggambarkan kemiripan visual. Label mengikuti dataset.

## Evaluasi dan pengujian

Pembagian terstratifikasi 80/10/10 dengan seed 42 mengikuti notebook sebelum penyaringan. Sebanyak 368 foto uji dibandingkan dengan 2.932 foto latih tanpa penyaringan duplikat interaktif. MinMaxScaler hanya dilatih pada subset latih yang valid. mAP@5 mengikuti definisi notebook yang membagi AP dengan jumlah hit di lima besar. F1 makro dan matriks kebingungan memakai label peringkat pertama. Angka arsip `data/metrics.json` berasal dari pembagian data lama dan ditampilkan terpisah.

```powershell
python -m services.catalog
python -m unittest discover -s tests -v
```

Pengujian integrasi mengharapkan artefak dan jumlah gambar pada koleksi saat ini. `index_dataset.py` tetap tersedia untuk eksperimen subset lama di `data/features_cache.npz`. Menjalankannya tidak memperbarui indeks di `models/`.

## Struktur

- `app.py` mengatur halaman. `views/` memuat lima tampilan.
- `components/ui.py` dan `assets/` memuat navigasi, galeri, CSS responsif, interaksi dan font beserta lisensi.
- `services/catalog.py` memvalidasi jalur, citra dan pembagian data.
- `services/retrieval.py` mengelola embedding, pemeringkatan, dan pengecekan kueri.
- `services/deep.py` memuat arsitektur dan transformasi inferensi dari notebook.
- `services/handcrafted.py` mengekstrak dan membandingkan fitur buatan tangan. `cbir_engine.py` mempertahankan antarmuka pencarian untuk skrip lama.

## Tim penelitian

Program Studi Informatika, Universitas Muhammadiyah Malang, mata kuliah Temu Kembali Citra.

- Rizqullah Atsir Dafa Childyasa Nusa (202310370311119)
- Ayesha Fahrelia Ningrum (202310370311277)
- Dosen pengampu Dr. Ir. Agus Eko Minarno, S.Kom., M.Kom., IPM., SMIEEE
