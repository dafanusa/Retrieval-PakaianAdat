"""Search uses the original cache row as the ID throughout the pipeline."""
import hashlib
import io
import logging
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
import streamlit as st
from PIL import Image

from services.catalog import FEATURES, MODELS, Item, catalog, split

BACKBONES = {
    "ft": "convnext_tiny.fb_in22k_ft_in1k",
    "pre": "convnext_tiny.fb_in22k_ft_in1k",
    "DINOv2-B": "vit_base_patch14_dinov2.lvd142m",
    "CLIP-B16": "vit_base_patch16_clip_224.openai",
}
NAMES = {"ft": "ConvNeXt Tiny Fine-Tuned", "pre": "ConvNeXt Tiny Pretrained",
         "DINOv2-B": "DINOv2-B", "CLIP-B16": "CLIP-B16"}
DIM = {"HSV": 1024, "GLCM": 72, "LBP": 10, "HOG": 8100}
FUSION = "Fusi fitur"
CUSTOM = "Fusi kustom"
CLASSIC = [FUSION, CUSTOM, *(f"{k} + Cosine" for k in DIM),
           "HSV + Chi-Square", "HSV + Histogram Intersection"]
NAMES.update({k: k for k in CLASSIC})
LOGGER = logging.getLogger(__name__)


def weights(key):
    if key == "ft":
        return MODELS / "cbir_deep_best.pt"
    return MODELS / (BACKBONES[key] + ".safetensors")


def archive(key):
    return MODELS / ("cbir_deep_embeddings.npz" if key in ("ft", "pre")
                     else "cbir_frozen_embeddings.npz")


@st.cache_resource(show_spinner=False)
def embedding(key):
    with np.load(archive(key)) as z:
        a = z[key].astype("float32")
    if a.shape != (len(catalog().labels), 512 if key == "ft" else 768):
        raise ValueError(f"Dimensi embedding {key} berbeda dari indeks.")
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-8):
        raise ValueError(f"Embedding {key} kosong atau tidak valid.")
    return a / norms


@st.cache_resource(show_spinner=False)
def available():
    valid = []
    for key in BACKBONES:
        try:
            embedding(key)
            valid.append(key)
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
            LOGGER.warning("Indeks %s tidak tersedia: %s", key, exc)
    return valid


@st.cache_resource(show_spinner=False)
def encoder(key, device="auto"):
    import torch
    from services.handcrafted import read_image
    from services.deep import Encoder

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    db = catalog()
    model = Encoder(key, len(np.unique(db.labels)), device)
    # Check references across the archive before accepting an external encoder.
    for i in db.rows[[0, len(db.rows)//2, -1]]:
        vec = model(read_image(db.by_id[i].path))
        match = float(vec @ embedding(key)[i])
        if not match > .96:
            raise ValueError(f"Encoder tidak cocok dengan embedding pada baris {i} ({match:.3f}).")
    return model


@st.cache_resource(show_spinner=False)
def classic():
    from services.handcrafted import CBIREngine

    db = catalog()
    engine = CBIREngine()
    engine.load_cache(FEATURES, split()[0])
    for name, dim in DIM.items():
        if engine.feature_raw[name].shape != (len(db.labels), dim):
            raise ValueError(f"Dimensi {name} tidak cocok.")
    return engine


@dataclass
class Query:
    raw: bytes
    row: int | None = None

    def __post_init__(self):
        if not self.raw or len(self.raw) > 15 * 1024**2:
            raise ValueError("Pilih gambar berukuran hingga 15 MB.")
        with Image.open(io.BytesIO(self.raw)) as im:
            if self.row is None and im.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Format harus JPG, PNG atau WebP.")
            if im.width * im.height > 32_000_000:
                raise ValueError("Pilih gambar yang lebih kecil dari 32 megapiksel.")
            im.load()
        self.digest = hashlib.sha256(self.raw).hexdigest()
        if self.row is not None and catalog().by_id[self.row].digest != self.digest:
            raise ValueError("Foto tidak sesuai indeks. Muat ulang katalog.")


@dataclass
class Match:
    item: Item
    score: float
    contributions: dict


@dataclass
class Result:
    method: str
    matches: list[Match]
    seconds: float
    visuals: dict
    source: str
    warning: str = ""


def thumbnail(image):
    import cv2
    return cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype("int16")


@lru_cache(maxsize=512)
def preview(path, digest):
    from services.handcrafted import read_image
    image = read_image(path)
    return thumbnail(image) if image is not None else None


def search(query, method, k, custom=None, device="auto"):
    from services.handcrafted import decode_image_bytes

    start = perf_counter()
    db = catalog()
    img = decode_image_bytes(query.raw)
    if img is None:
        raise ValueError("Berkas gambar gagal dibaca.")
    warning, visuals, parts = "", {}, {}
    if method in BACKBONES:
        try:
            vectors = embedding(method)
            if query.row is not None:
                q = vectors[query.row]
                source = "Embedding koleksi"
            else:
                try:
                    model = encoder(method, device)
                    q = model(img)
                except RuntimeError:
                    if device != "auto":
                        raise
                    model = encoder(method, "cpu")
                    q = model(img)
                    warning = "Inferensi otomatis gagal. Gambar diproses memakai CPU."
                source = f"Inferensi {model.device.upper()} + flip horizontal"
            scores = vectors @ q
            visuals = {"dim": len(q)}
        except Exception:
            LOGGER.exception("Encoder atau indeks tidak dapat digunakan")
            warning = f"{NAMES[method]} gagal dimuat atau divalidasi. Hasil ini memakai Fusi fitur."
            method = FUSION
    if method in CLASSIC:
        scores, parts, visuals = classic().scores(img, method, custom, query.row)
        source = "Ekstraksi fitur" if query.row is None else "Fitur koleksi"
    elif method not in BACKBONES:
        raise ValueError("Metode tidak dikenal.")
    # A single photograph may appear under different names or JPEG encodings.
    seen = [thumbnail(img)]
    matches = []
    for row in db.rows[np.argsort(-scores[db.rows], kind="stable")]:
        item = db.by_id[row]
        if item.digest == query.digest or not item.path.is_file():
            continue
        candidate = preview(item.path, item.digest)
        if candidate is None or any(np.abs(candidate - prev).mean() < 3 for prev in seen):
            continue
        seen.append(candidate)
        matches.append(Match(item, float(np.clip(scores[row], -1, 1)),
                             {name: float(values[row]) for name, values in parts.items()}))
        if len(matches) == k:
            break
    return Result(method, matches, perf_counter()-start, visuals, source, warning)