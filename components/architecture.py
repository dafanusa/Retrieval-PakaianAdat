"""Diagram of the experiments in the CBIR notebook."""
from html import escape

import streamlit as st

from components.ui import ASSETS, block, button, icon, photo, picks


def architecture(db):
    st.html(ASSETS / "architecture.css")
    examples = ""
    for row in picks()[:2]:
        label = escape(db.by_id[row].label)
        examples += f"""<figure><img src="{photo(row, 280)}" alt="Pakaian adat {label}">
                        <figcaption>{label}</figcaption></figure>"""
    count = f"{len(db.rows):,}".replace(",", ".")
    lanes = [
        ("jade", "layers", "Fitur visual", "HSV untuk warna, GLCM dan LBP untuk tekstur, HOG untuk bentuk.",
         "Fusi berbobot", "Uji bobot dalam kelipatan 0,25. Pilih kombinasi dengan mAP@5 tertinggi."),
        ("indigo", "chip", "ConvNeXt Tiny", "Pelatihan dengan ArcFace menghasilkan vektor 512 dimensi.",
         "Fusi hibrida", "Gabungkan skor model dan fitur visual. Uji perluasan kueri dengan hasil teratas."),
        ("violet", "scan", "DINOv2 dan CLIP", "Kedua model menghasilkan vektor 768 dimensi tanpa pelatihan ulang.",
         "Uji efisiensi", "Atur bobot kedua model dan uji distilasi ke MobileNetV2 yang lebih ringan."),
    ]
    paths = "".join(f"""
        <div class="lane {color}">
          <div class="node">
            <div class="lane-tag">{icon(symbol)} Jalur {number}</div>
            <strong>{name}</strong><p>{description}</p>
          </div>
          <div class="node validation">
            <strong>{validation}</strong><p>{detail}</p>
          </div>
        </div>""" for number, (color, symbol, name, description, validation, detail)
                    in enumerate(lanes, 1))
    block("architecture", f"""
      <section class="architecture" aria-labelledby="architecture-title">
        <div class="flex">
          <h2 id="architecture-title">Arsitektur sistem</h2>
          {button("Lihat evaluasi" + icon("arrow"), "evaluasi", "more")}
        </div>
        <div class="pipeline">
          <h3 class="input-heading"><b>01</b> Persiapan data</h3>
          <div class="dataset">
            <div class="samples">{examples}</div>
            <strong>{count} citra lokal</strong>
            <p>{len(db.categories)} kategori daerah</p>
            <div class="preprocess">
              <strong>Pembagian data</strong>
              <p>80% latih · 10% validasi · 10% uji</p>
            </div>
            <div class="preprocess">
              <strong>Praproses citra</strong>
              <p>Periksa duplikat dan ubah ukuran foto ke 256 × 256 atau 224 × 224 piksel.</p>
            </div>
          </div>
          <h3 class="feature-heading"><b>02</b> Ekstraksi fitur</h3>
          <h3 class="validation-heading"><b>03</b> Fusi dan validasi</h3>
          <h3 class="paired-heading"><b>02–03</b> Ekstraksi fitur, fusi dan validasi</h3>
          {paths}
          <h3 class="output-heading"><b>04</b> Evaluasi dan analisis</h3>
          <div class="outputs">
            <div class="node">{icon("search")}<strong>Hasil pencarian</strong>
              <p>Ukur urutan dan relevansi hasil dengan mAP@5, MRR, P@K, dan nDCG@5.</p></div>
            <div class="node">{icon("grid")}<strong>Prediksi daerah</strong>
              <p>Bandingkan label hasil pertama dengan label asli melalui matriks kebingungan dan F1 makro.</p></div>
            <div class="node highlight">{icon("image")}<strong>Analisis visual</strong>
              <p>Tinjau foto teratas, skor kemiripan, dan ciri yang membedakan busana.</p></div>
          </div>
        </div>
      </section>""")
