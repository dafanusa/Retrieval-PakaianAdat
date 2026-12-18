from html import escape

import streamlit as st
from PIL import Image

from components.ui import block, cards, photo, picks, title
from services.catalog import catalog
from services.retrieval import (CLASSIC, CUSTOM, DIM, NAMES, Query, available,
                                search, weights)


def reset():
    ss = st.session_state
    ss.query = ss.result = None
    ss.upload_id = ss.get("upload_id", 0) + 1


def upload(key):
    ss = st.session_state
    ss.query = ss.result = None
    file = ss.get(key)
    if file is not None:
        try:
            ss.query = Query(file.getvalue())
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            ss.input_error = f"Gambar tidak dapat digunakan. {exc}"


def analysis(result):
    vis = result.visuals
    with st.expander("Lihat Detail Analisis"):
        if "dim" in vis:
            st.write(f"{NAMES[result.method]} mengubah foto menjadi vektor {vis['dim']} dimensi. "
                     "Vektor foto asli dan versi yang dibalik horizontal digabung lalu dinormalisasi L2. "
                     "Skor kosinus tertinggi berada di urutan pertama.")
            return
        import pandas as pd
        import plotly.express as px

        st.write("Kontribusi tiap fitur terhadap skor akhir")
        st.dataframe(pd.DataFrame([{"Daerah": m.item.label, **m.contributions}
                                   for m in result.matches]), hide_index=True)
        st.caption("Tahap pengolahan dan representasi fitur. Hanya fitur pada tabel di atas yang menentukan skor.")
        for names in [[("rgb", "RGB"), ("gray", "Grayscale CLAHE"), ("mask", "GrabCut")],
                      [("foreground", "Objek"), ("lbp_map", "Peta LBP"), ("hog_map", "Gradien HOG")]]:
            for col, (field, label) in zip(st.columns(3), names):
                col.image(vis[field], caption=label, width="stretch")
        for field, label in [("hsv_hist", "Histogram HSV"), ("glcm", "Karakteristik GLCM"),
                             ("lbp_hist", "Histogram LBP")]:
            fig = px.bar(x=range(len(vis[field])), y=vis[field], title=label,
                         labels={"x": "Indeks fitur", "y": "Nilai"}, color_discrete_sequence=["#700B23"])
            fig.update_layout(height=265, margin=dict(t=44, b=10))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render():
    ss = st.session_state
    title("Pencarian citra", "Temukan Busana Adat Serupa",
          "Unggah foto atau pilih contoh untuk menemukan busana dengan kemiripan visual tertinggi.")
    left, right = st.columns([1.12, 1], gap="large")
    with left, st.container(border=True, key="drop"):
        st.subheader("Gambar pencarian")
        key = "input_" + str(ss.get("upload_id", 0))
        st.file_uploader("Pilih atau seret gambar", type=["jpg","jpeg","png","webp"],
                         key=key, on_change=upload, args=(key,), max_upload_size=15)
        if ss.get("input_error"):
            st.error(ss.pop("input_error"))
        query = ss.get("query")
        if query:
            st.image(query.raw, width="stretch")
            st.button("Hapus gambar", on_click=reset, icon=":material/delete:")
        st.caption("Atau coba foto dari koleksi")
        examples = ""
        for row in picks()[3:9]:
            label = escape(catalog().by_id[row].label)
            examples += f'<button data-action="sample:{row}" aria-label="Pilih {label}" title="{label}"><img src="{photo(row,180)}" alt="{label}"></button>'
        block("samples", f'<div class="examples">{examples}</div>')
    submitted = False
    with right, st.container(border=True, key="settings"):
        st.subheader("Pengaturan pencarian")
        internal = query is not None and query.row is not None
        deep = [key for key in available() if weights(key).exists() or internal]
        if "ft" not in deep:
            st.warning("ConvNeXt Fine-Tuned tidak tersedia. Gunakan Fusi fitur atau metode lain.")
        options = deep + CLASSIC
        method = st.selectbox("Metode pencarian", options, format_func=NAMES.get,
                              index=0 if "ft" in deep else options.index(CLASSIC[0]))
        if internal:
            st.caption("Foto koleksi menggunakan fitur tersimpan. Foto yang identik dikeluarkan dari hasil.")
        else:
            limited = [NAMES[k] for k in available() if k not in deep]
            if limited:
                st.caption("Hanya untuk foto koleksi karena encoder lokal belum tersedia — " + ", ".join(limited) + ".")
        k = st.radio("Jumlah hasil", [3, 5, 10, 15], horizontal=True, index=1)
        custom = None
        with st.expander("Pengaturan lanjutan", expanded=method == CUSTOM):
            if method == CUSTOM:
                st.caption("Bobot dinormalisasi otomatis agar totalnya 100%.")
                custom = {key: st.slider(key, 0, 100, v) for key, v in zip(DIM, [75,0,0,25])}
            elif method in deep and not internal:
                st.caption("Otomatis memakai CUDA bila tersedia. Pilih CPU untuk memproses tanpa GPU.")
            else:
                st.caption("Pilih Fusi kustom untuk mengatur bobot warna, tekstur, dan bentuk.")
            device = st.selectbox("Perangkat inferensi", ["auto", "cpu"], disabled=internal or method not in deep,
                                  format_func=lambda v: "Otomatis" if v == "auto" else "CPU")
        if st.button("Cari Gambar Serupa", type="primary", width="stretch",
                     icon=":material/search:", disabled=query is None):
            ss.result = None
            with st.spinner("Menganalisis gambar dan mengurutkan koleksi…", show_time=True):
                try:
                    ss.result = search(query, method, k, custom, device)
                    submitted = True
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(str(exc))
    result = ss.get("result")
    if result:
        if result.warning:
            st.warning(result.warning)
        if not result.matches:
            st.info("Belum ada foto lain yang cocok.")
            return
        top = result.matches[0]
        st.html(f"""<div id="hasil" class="intro"><div class="eyebrow">Hasil pencarian terakhir</div>
          <h2>{escape(top.item.label)} · {top.score:.2%}</h2>
          <p>{NAMES[result.method]} · {len(result.matches)} hasil · {result.source} · {result.seconds:.3f} detik</p></div>""")
        st.caption("Persentase menunjukkan kemiripan visual. Skor ini tidak menyatakan kepastian asal busana.")
        block("hits", cards([m.item.row for m in result.matches], result.matches))
        if submitted:
            st.html("""<script>requestAnimationFrame(() => {
              document.getElementById("hasil")?.scrollIntoView({block:"start",
                  behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"});
            });</script>""", unsafe_allow_javascript=True)
        analysis(result)