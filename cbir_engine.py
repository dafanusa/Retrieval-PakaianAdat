"""Compatibility API for existing scripts. The web app uses services.retrieval."""
import numpy as np
from services.handcrafted import (CBIREngine as FeatureEngine, DEFAULT_WEIGHTS, VALID_EXT,
                                  apply_white_background, clean_label, decode_image_bytes,
                                  extract_all_features, extract_glcm, extract_hog_feature,
                                  extract_hsv, extract_lbp, preprocess_image, read_image)


class CBIREngine(FeatureEngine):
    def search(self, query_img_bgr, top_k=5, method="Fusion 4 Fitur (Optimal)", custom_weights=None):
        if not self.is_ready:
            raise RuntimeError("Database CBIR belum dimuat atau kosong.")
        if method == "Custom Feature Fusion":
            method = "Fusi kustom"
            custom_weights = custom_weights or DEFAULT_WEIGHTS
        scores, _, vis = self.scores(query_img_bgr, method, custom_weights)
        features = (vis["hsv_hist"], vis["glcm"], vis["lbp_hist"], vis["hog"])
        parts = self.cosine_scores(dict(zip(DEFAULT_WEIGHTS, features)))
        results = []
        for rank, idx in enumerate(np.argsort(-scores)[:top_k], 1):
            results.append({"rank": rank, "path": self.gallery_paths[idx],
                            "label": self.gallery_labels[idx], "score": float(scores[idx]),
                            **{"score_" + name.lower(): float(values[idx])
                               for name, values in parts.items()}})
        return results, vis