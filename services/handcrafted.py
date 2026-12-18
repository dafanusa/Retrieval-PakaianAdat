"""
cbir_engine.py
Core Content-Based Image Retrieval (CBIR) Engine
Project: Nusa Citra (37 kategori daerah)
Ekstraksi dan fusi fitur HSV, GLCM, LBP, dan HOG.
"""

import os
import re
import cv2
import numpy as np
from skimage.feature import graycoprops, local_binary_pattern, hog
from sklearn.preprocessing import MinMaxScaler, normalize

# ==========================================
# KONFIGURASI PARAMETER FITUR
# ==========================================
IMG_SIZE = (256, 256)
VALID_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

# HSV Histogram Bins (16 x 8 x 8 = 1024 dimensi)
H_BINS, S_BINS, V_BINS = 16, 8, 8

# GLCM Texture Parameters (3 x 4 x 6 = 72 dimensi)
GLCM_LEVELS = 32
GLCM_DISTANCES = [1, 2, 3]
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]
GLCM_PROPS = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']

# LBP Parameters (Uniform: 10 dimensi)
LBP_POINTS, LBP_RADIUS = 8, 1
LBP_METHOD = 'uniform'

# HOG Parameters (Orientations 9, Cell 16x16, Block 2x2 = 8100 dimensi)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)

# Preprocessing Constants
USE_CLAHE_FOR_TEXTURE = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# Bobot Default Optimal dari Hasil Validasi Eksperimen
DEFAULT_WEIGHTS = {
    'HSV': 0.75,
    'GLCM': 0.00,
    'LBP': 0.00,
    'HOG': 0.25
}

def clean_label(folder_name):
    """Membersihkan nama folder menjadi nama provinsi yang rapi."""
    name = re.sub(r'(?i)^\s*pakaian\s+adat\s*', '', folder_name).strip()
    return re.sub(r'\s+', ' ', name).title()

def read_image(path):
    """Membaca citra dari path (mendukung unicode path di Windows)."""
    if isinstance(path, bytes):
        arr = np.frombuffer(path, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if not os.path.exists(path):
        return None
    arr = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def decode_image_bytes(image_bytes):
    """Mendekode byte buffer citra (misal dari st.file_uploader)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def preprocess_image(img_bgr, iterations=5):
    """
    Pipeline Preprocessing:
    1. Resize ke (256, 256)
    2. Konversi LAB + CLAHE pada kanal L (Luminance)
    3. GrabCut Foreground Segmentation dengan margin 4%
    4. Operasi Morfologi (Opening + Closing)
    """
    if img_bgr is None:
        raise ValueError('Citra gagal dibaca.')

    resized_bgr = cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    # CLAHE pada kanal L di ruang LAB
    lab = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    l_clahe = clahe.apply(l)
    clahe_bgr = cv2.cvtColor(cv2.merge([l_clahe, a, b]), cv2.COLOR_LAB2BGR)
    gray_clahe = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2GRAY)

    # GrabCut
    h, w = resized_bgr.shape[:2]
    mx, my = max(1, int(w * 0.04)), max(1, int(h * 0.04))
    rect = (mx, my, w - 2 * mx, h - 2 * my)
    gc_mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(resized_bgr, gc_mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # Morfologi untuk menghilangkan noise kecil & menutup celah
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    texture_gray = gray_clahe if USE_CLAHE_FOR_TEXTURE else cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
    return rgb, texture_gray, mask

def apply_white_background(rgb, mask):
    """Menempelkan foreground hasil segmentasi ke latar putih."""
    out = rgb.copy()
    out[mask == 0] = 255
    return out

def extract_hsv(rgb, mask):
    """Ekstraksi Histogram Warna 3D HSV (16 x 8 x 8 = 1024 bin)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], mask,
        [H_BINS, S_BINS, V_BINS], [0, 180, 0, 256, 0, 256]
    ).flatten().astype(np.float32)
    return hist / (hist.sum() + 1e-10)

def extract_glcm(gray, mask):
    """Ekstraksi Fitur Tekstur GLCM (Gray-Level Co-occurrence Matrix) 32 Level."""
    q = np.minimum(gray // (256 // GLCM_LEVELS), GLCM_LEVELS - 1).astype(np.uint8)
    valid = mask > 0
    h, w = q.shape
    feats = []
    for d in GLCM_DISTANCES:
        for angle in GLCM_ANGLES:
            dy = int(round(-np.sin(angle) * d))
            dx = int(round(np.cos(angle) * d))
            y1a, y1b = max(0, -dy), min(h, h - dy)
            x1a, x1b = max(0, -dx), min(w, w - dx)
            y2a, y2b = y1a + dy, y1b + dy
            x2a, x2b = x1a + dx, x1b + dx
            aa = q[y1a:y1b, x1a:x1b]
            bb = q[y2a:y2b, x2a:x2b]
            vp = valid[y1a:y1b, x1a:x1b] & valid[y2a:y2b, x2a:x2b]
            if not np.any(vp):
                feats.extend([0.0] * (len(GLCM_PROPS) + 1))
                continue
            mat = np.zeros((GLCM_LEVELS, GLCM_LEVELS), dtype=np.uint32)
            np.add.at(mat, (aa[vp], bb[vp]), 1)
            np.add.at(mat, (bb[vp], aa[vp]), 1)
            glcm = mat.astype(np.float64)
            glcm /= (glcm.sum() + 1e-12)
            glcm = glcm[:, :, None, None]
            for prop in GLCM_PROPS:
                feats.append(float(graycoprops(glcm, prop)[0, 0]))
            p = glcm[:, :, 0, 0]
            feats.append(float(-np.sum(p * np.log2(p + 1e-12))))  # Entropy
    return np.asarray(feats, dtype=np.float32)

def extract_lbp(gray, mask):
    """Ekstraksi Pola Tekstur Lokal LBP (Local Binary Pattern) Uniform."""
    lbp = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method=LBP_METHOD)
    n_bins = LBP_POINTS + 2
    vals = lbp[mask > 0]
    if len(vals) == 0:
        vals = lbp.flatten()
    hist, _ = np.histogram(vals, bins=np.arange(0, n_bins + 1), range=(0, n_bins))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-10), lbp

def extract_hog_feature(gray, mask):
    """Ekstraksi Bentuk/Struktur Tepi HOG (Histogram of Oriented Gradients)."""
    gray_obj = gray.copy()
    gray_obj[mask == 0] = 0
    feat, hog_img = hog(
        gray_obj, orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm='L2-Hys', visualize=True, feature_vector=True
    )
    feat = feat.astype(np.float32)
    feat /= (np.linalg.norm(feat) + 1e-10)
    return feat, hog_img

def extract_all_features(img_bgr, iterations=5, return_visuals=False):
    """Ekstraksi 4 fitur sekaligus (HSV, GLCM, LBP, HOG)."""
    rgb, gray, mask = preprocess_image(img_bgr, iterations=iterations)
    hsv = extract_hsv(rgb, mask)
    glcm = extract_glcm(gray, mask)
    lbp_hist, lbp_map = extract_lbp(gray, mask)
    hog_feat, hog_map = extract_hog_feature(gray, mask)
    features = (hsv, glcm, lbp_hist, hog_feat)
    if return_visuals:
        # Konversi lbp_map ke uint8 & heatmap colormap untuk visualisasi optimal di UI
        lbp_min, lbp_max = float(lbp_map.min()), float(lbp_map.max())
        if lbp_max > lbp_min:
            lbp_scaled = ((lbp_map - lbp_min) / (lbp_max - lbp_min) * 255).astype(np.uint8)
        else:
            lbp_scaled = np.zeros(lbp_map.shape, dtype=np.uint8)
        lbp_colormap = cv2.applyColorMap(lbp_scaled, cv2.COLORMAP_INFERNO)
        lbp_rgb = cv2.cvtColor(lbp_colormap, cv2.COLOR_BGR2RGB)

        # Konversi hog_map ke uint8
        hog_min, hog_max = float(hog_map.min()), float(hog_map.max())
        if hog_max > hog_min:
            hog_scaled = ((hog_map - hog_min) / (hog_max - hog_min) * 255).astype(np.uint8)
        else:
            hog_scaled = np.zeros(hog_map.shape, dtype=np.uint8)

        vis = {
            'rgb': rgb,
            'gray': gray,
            'mask': mask,
            'foreground': apply_white_background(rgb, mask),
            'lbp_map': lbp_rgb,
            'hog_map': hog_scaled,
            'hsv_hist': hsv,
            'lbp_hist': lbp_hist
        }
        return features, vis
    return features

# ==========================================
# CBIR ENGINE MANAGER KELAS
# ==========================================
class CBIREngine:
    def __init__(self, cache_path=None):
        self.gallery_paths = []
        self.gallery_labels = []
        self.feature_raw = {}
        self.feature_norm = {}
        self.scalers = {}
        self.is_ready = False

        if cache_path and os.path.exists(cache_path):
            self.load_cache(cache_path)

    def load_cache(self, cache_path, train=None):
        """Memuat galeri fitur yang telah diindeks."""
        z = np.load(cache_path, allow_pickle=True)
        self.gallery_paths = [str(p) for p in z['paths']]
        self.gallery_labels = np.asarray([str(l) for l in z['labels']])
        
        self.feature_raw = {
            'HSV': z['hsv'].astype(np.float32),
            'GLCM': z['glcm'].astype(np.float32),
            'LBP': z['lbp'].astype(np.float32),
            'HOG': z['hog'].astype(np.float32),
        }
        
        z.close()
        # Fit MinMaxScaler pada subset latih dan normalisasi L2
        self.scalers = {}
        self.feature_norm = {}
        for name, X in self.feature_raw.items():
            scaler = MinMaxScaler()
            scaler.fit(X if train is None else X[train])
            X_scaled = scaler.transform(X)
            self.scalers[name] = scaler
            self.feature_norm[name] = normalize(X_scaled, norm='l2').astype(np.float32)

        self.is_ready = True
        print(f"[CBIREngine] Cache berhasil dimuat: {len(self.gallery_paths)} citra, {len(np.unique(self.gallery_labels))} kelas.")


    def scores(self, img, method, custom=None, row=None):
        """Return scores in cache order, weighted contributions and query visuals."""
        features, vis = extract_all_features(img, return_visuals=True)
        query = dict(zip(DEFAULT_WEIGHTS, features))
        if row is not None:
            query = {name: data[row] for name, data in self.feature_raw.items()}
        vis.update(hsv_hist=query["HSV"], glcm=query["GLCM"], lbp_hist=query["LBP"], hog=query["HOG"])
        if method in ("HSV + Chi-Square", "HSV + Histogram Intersection"):
            g, q = self.feature_raw["HSV"], query["HSV"]
            if method.endswith("Chi-Square"):
                score = 1 - 0.5 * np.sum((g-q)**2 / (g+q+1e-10), axis=1)
            else:
                score = np.minimum(g, q).sum(axis=1)
            return score, {method: score}, vis

        weights = DEFAULT_WEIGHTS
        if method == "Fusi kustom":
            if not custom or sum(custom.values()) <= 0:
                raise ValueError("Naikkan setidaknya satu bobot fitur.")
            weights = {name: v/sum(custom.values()) for name, v in custom.items()}
        elif method.endswith(" + Cosine"):
            weights = {method.split()[0]: 1.}
        selected = {key: query[key] for key, weight in weights.items() if weight}
        parts = {name: weights[name] * values
                 for name, values in self.cosine_scores(selected).items()}
        return sum(parts.values()), parts, vis

    def cosine_scores(self, features):
        scores = {}
        for name, feature in features.items():
            q = self.scalers[name].transform(feature[None, :])
            scores[name] = self.feature_norm[name] @ normalize(q)[0]
        return scores
