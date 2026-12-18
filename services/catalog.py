"""Mapping a stable notebook row to an available image on this machine."""
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset-pakaian-adat"
MODELS = ROOT / "models"
FEATURES = MODELS / "cbir_hsv_glcm_lbp_hog_cache.npz"
REPORT = json.loads((ROOT / "data/metrics.json").read_text(encoding="utf8"))
MANIFEST = ROOT / ".cache" / "images.json"


def pretty(label):
    name = label.removeprefix("Pakaian Adat ")
    for short in ("Dki", "Di ", "Ntb", "Ntt"):
        name = name.replace(short, short.upper())
    return name


REGIONS = {pretty(name): group for group, names in REPORT["province_regions"].items()
           for name in names}


@dataclass(frozen=True)
class Item:
    row: int
    path: Path
    label: str
    digest: str

    @property
    def region(self):
        return REGIONS.get(self.label, "Lainnya")


@dataclass
class Catalog:
    labels: np.ndarray
    by_id: dict[int, Item]
    rows: np.ndarray

    @property
    def categories(self):
        return sorted({item.label for item in self.by_id.values()})


def validate(path):
    try:
        raw = path.read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
        return hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


@st.cache_resource(show_spinner=False)
def catalog():
    # Only the locally prepared path array contains Python objects.
    with np.load(FEATURES, allow_pickle=True) as db:
        paths, labels = db["paths"], db["labels"].astype(str)
    if labels.shape != (len(paths),):
        raise ValueError("Jumlah label dan jalur gambar berbeda.")
    try:
        old = json.loads(MANIFEST.read_text())
    except (OSError, ValueError):
        old = {}
    pending, records, files = {}, {}, {}
    for i, (raw, label) in enumerate(zip(paths, labels)):
        parts = PurePosixPath(str(raw).replace("\\", "/")).parts
        if len(parts) < 2 or any(p.startswith(".") for p in parts):
            continue
        folder, name = parts[-2:]
        if " ".join(folder.split()).title() != label:
            raise ValueError(f"Label baris {i} tidak cocok dengan folder sumber.")
        path = DATASET / folder / name
        try:
            info = path.stat()
        except OSError:
            continue
        key = f"{folder}/{name}"
        signature = [info.st_size, info.st_mtime_ns]
        files[i] = (key, path)
        cached = old.get(key)
        if cached and cached[:2] == signature:
            records[key] = cached
        else:
            records[key] = signature
            pending[key] = path
    if pending:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for key, digest in zip(pending, pool.map(validate, pending.values())):
                records[key].append(digest)
    if records != old:
        try:
            MANIFEST.parent.mkdir(exist_ok=True)
            with NamedTemporaryFile("w", dir=MANIFEST.parent, delete=False) as tmp:
                json.dump(records, tmp)
            os.replace(tmp.name, MANIFEST)
        except OSError:
            pass  # Read-only deployments can still use the in-memory index.
    items = {i: Item(i, path, pretty(labels[i]), records[key][2])
             for i, (key, path) in files.items() if records[key][2]}
    if not items:
        raise ValueError("Tidak ada foto valid. Periksa folder dataset-pakaian-adat.")
    return Catalog(labels, items, np.array(list(items)))


@st.cache_resource(show_spinner=False)
def split():
    """Reproduce the notebook split BEFORE filtering missing/hidden rows."""
    from sklearn.model_selection import train_test_split

    db = catalog()
    train, temp = train_test_split(np.arange(len(db.labels)), test_size=.2,
                                   random_state=42, stratify=db.labels)
    _, test = train_test_split(temp, test_size=.5, random_state=42,
                               stratify=db.labels[temp])
    return tuple(rows[np.isin(rows, db.rows)] for rows in (train, test))


if __name__ == "__main__":
    db = catalog()
    print(len(db.rows), len(db.categories), [len(rows) for rows in split()])
