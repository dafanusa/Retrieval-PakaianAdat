import streamlit as st

from components.architecture import architecture
from components.ui import title
from services.catalog import REPORT, catalog


def render():
    title("Tentang Nusa Citra", "Warisan budaya dalam gambar",
          "Sebuah proyek mata kuliah Temu Kembali Citra di Program Studi Informatika, Universitas Muhammadiyah Malang.")
    db = catalog()
    st.write("Nusa Citra membandingkan isi foto dengan koleksi pakaian adat Indonesia. "
             "Dengan teknik Content-Based Image Retrieval (CBIR), kamu bisa menemukan busana "
             "yang mirip tanpa perlu mengetahui nama daerahnya.")
    architecture(db)
    with st.expander("Detail metodologi dan rumus"):
        st.write("Saat pencarian, sistem mengurutkan foto berdasarkan kemiripan visual. "
                 "Nama daerah mengikuti label dataset. Fusi hibrida, perluasan kueri, dan distilasi "
                 "merupakan eksperimen di notebook. Evaluasi di website membandingkan empat "
                 "embedding dan fusi fitur pada data lokal.")
        st.write("Citra diubah menjadi 256 × 256 piksel. Jalur fitur buatan tangan menggunakan CLAHE pada kanal L di ruang LAB (2,0 dan 8 × 8), GrabCut dengan margin 4% dan lima iterasi, lalu opening dan closing memakai kernel elips 5 × 5.")
        for k, v in REPORT["summary"]["features"].items():
            st.write(f"**{k}** — {v}")
        st.write("MinMaxScaler mempelajari data latih. Setiap fitur dinormalisasi sebelum dibandingkan dengan kosinus.")
        st.latex(r"\hat x=\frac{\operatorname{MinMax}_{train}(x)}{\|\operatorname{MinMax}_{train}(x)\|_2}")
        st.latex(r"S(q,g)=\sum_{i=1}^D\hat q_i\hat g_i")
        st.latex(r"S_{fusi}=\sum_f w_f S_f,\quad\sum_f w_f=1")
        st.write("Bobot bawaan laporan validasi adalah HSV 0,75 dan HOG 0,25. GLCM dan LBP memiliki bobot nol. Untuk pencarian deep learning, citra RGB diubah dari 256 ke 224 piksel dan dinormalisasi sesuai encoder. Vektor citra asli serta hasil balik horizontal dijumlah dan dinormalisasi L2.")
    st.html("""
        <section class="research-team" aria-labelledby="team-title">
            <h2 id="team-title">Tim penelitian</h2>
            <dl>
                <div>
                    <dt>Peneliti</dt>
                    <dd>Rizqullah Atsir Dafa Childyasa Nusa
                        <span>NIM 202310370311119</span></dd>
                </div>
                <div>
                    <dt>Peneliti</dt>
                    <dd>Ayesha Fahrelia Ningrum
                        <span>NIM 202310370311277</span></dd>
                </div>
                <div>
                    <dt>Dosen pengampu</dt>
                    <dd>Dr. Ir. Agus Eko Minarno
                        <span>S.Kom., M.Kom., IPM.</span></dd>
                </div>
            </dl>
        </section>
    """)
