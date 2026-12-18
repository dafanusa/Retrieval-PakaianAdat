"""
index_dataset.py
Script untuk mengekstraksi dan mengindeks basis data galeri citra pakaian adat ke file npz cache.
"""

import os
import re
import argparse
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from services.handcrafted import (
    extract_all_features, read_image, clean_label, VALID_EXT
)

DEFAULT_DATASET = os.path.join(os.path.dirname(__file__), "dataset-pakaian-adat")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'data')
OUTPUT_CACHE = os.path.join(OUTPUT_DIR, 'features_cache.npz')
SAMPLE_QUERY_DIR = os.path.join(OUTPUT_DIR, 'sample_queries')

def main():
    parser = argparse.ArgumentParser(description="Indexing Database CBIR Pakaian Adat")
    parser.add_argument('--dataset', type=str, default=DEFAULT_DATASET, help="Path ke folder dataset pakaian adat")
    parser.add_argument('--samples_per_class', type=int, default=8, help="Jumlah sampel citra per kelas yang diindeks (default: 8 untuk kecepatan & representasi)")
    parser.add_argument('--all', action='store_true', help="Indeks seluruh citra database (2948 citra train)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_QUERY_DIR, exist_ok=True)

    print(f"=== CBIR Indexing Pipeline ===")
    print(f"Dataset path : {args.dataset}")
    assert os.path.isdir(args.dataset), f"Dataset tidak ditemukan: {args.dataset}"

    # Pindai seluruh citra
    image_paths, labels = [], []
    for cls in sorted(os.listdir(args.dataset)):
        cls_dir = os.path.join(args.dataset, cls)
        if not os.path.isdir(cls_dir) or cls.startswith('.'):
            continue
        for root, dirs, filenames in os.walk(cls_dir):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for fname in sorted(filenames):
                if fname.lower().endswith(VALID_EXT) and not fname.startswith('._'):
                    image_paths.append(os.path.join(root, fname))
                    labels.append(clean_label(cls))

    labels = np.asarray(labels)
    unique_classes = np.unique(labels)
    print(f"Total citra ditemukan: {len(image_paths)} | Total kelas: {len(unique_classes)}")

    # Split 80:10:10 sesuai eksperimen notebook
    idx_all = np.arange(len(image_paths))
    idx_train, idx_temp = train_test_split(idx_all, test_size=0.20, random_state=42, stratify=labels)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=42, stratify=labels[idx_temp])
    print(f"Dataset Split: Train={len(idx_train)} | Val={len(idx_val)} | Test={len(idx_test)}")

    # Simpan beberapa sampel test images untuk demonstrasi live query di dashboard
    print("\nMenyimpan sampel citra uji (test set) untuk fitur demo...")
    saved_samples = {}
    demo_classes = ['Aceh', 'Bali', 'Jawa Barat', 'Jawa Tengah', 'Papua', 'Sulawesi Tenggara', 'Di Yogyakarta', 'Sumatera Barat', 'Kalimantan Timur']
    for qi in idx_test:
        cls_name = labels[qi]
        if any(d.lower() in cls_name.lower() for d in demo_classes) and cls_name not in saved_samples:
            img = read_image(image_paths[qi])
            if img is not None:
                fname = f"sample_{cls_name.replace(' ', '_')}.jpg"
                out_p = os.path.join(SAMPLE_QUERY_DIR, fname)
                import cv2
                cv2.imwrite(out_p, img)
                saved_samples[cls_name] = out_p
                if len(saved_samples) >= 8:
                    break
    print(f"Tersimpan {len(saved_samples)} citra sampel uji di: {SAMPLE_QUERY_DIR}")

    # Pilih subset galeri yang akan diindeks
    if args.all:
        selected_idx = idx_train
        print(f"Mengindeks seluruh data train: {len(selected_idx)} citra...")
    else:
        # Ambil K sampel per kelas dari idx_train
        k = args.samples_per_class
        selected_idx = []
        for cls in unique_classes:
            cls_train_indices = [idx for idx in idx_train if labels[idx] == cls]
            selected_idx.extend(cls_train_indices[:k])
        selected_idx = np.asarray(selected_idx)
        print(f"Mengindeks {k} sampel per kelas ({len(selected_idx)} citra total dari {len(unique_classes)} kelas)...")

    # Ekstraksi fitur
    feat_hsv, feat_glcm, feat_lbp, feat_hog = [], [], [], []
    valid_paths, valid_labels = [], []
    failed = 0

    print("\nMengekstraksi fitur (HSV, GLCM, LBP, HOG)...")
    for idx in tqdm(selected_idx):
        path = image_paths[idx]
        lab = labels[idx]
        try:
            img = read_image(path)
            if img is None:
                failed += 1
                continue
            feats = extract_all_features(img, iterations=5)
            feat_hsv.append(feats[0])
            feat_glcm.append(feats[1])
            feat_lbp.append(feats[2])
            feat_hog.append(feats[3])
            valid_paths.append(path)
            valid_labels.append(lab)
        except Exception as e:
            failed += 1

    print(f"\nEkstraksi selesai! Sukses: {len(valid_paths)}, Gagal: {failed}")

    # Simpan ke npz
    np.savez_compressed(
        OUTPUT_CACHE,
        hsv=np.asarray(feat_hsv, dtype=np.float32),
        glcm=np.asarray(feat_glcm, dtype=np.float32),
        lbp=np.asarray(feat_lbp, dtype=np.float32),
        hog=np.asarray(feat_hog, dtype=np.float32),
        paths=np.asarray(valid_paths, dtype=object),
        labels=np.asarray(valid_labels, dtype=object)
    )
    print(f"Cache berhasil disimpan di: {OUTPUT_CACHE}")
    print("Ukuran file:", os.path.getsize(OUTPUT_CACHE) / (1024*1024), "MB")

if __name__ == '__main__':
    main()
