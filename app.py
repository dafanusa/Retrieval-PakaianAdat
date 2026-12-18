"""Nusa Citra · Streamlit entry point."""
import streamlit as st

st.set_page_config(page_title="Nusa Citra · Busana Adat Indonesia", layout="wide",
                   initial_sidebar_state="collapsed")

from components.ui import PAGES, footer, header
from views import home, gallery, search, evaluation, about

page = st.query_params.get("halaman", "beranda")
if page not in PAGES:
    page = "beranda"
header(page)
try:
    if "loaded" not in st.session_state:
        from services.catalog import catalog
        from services.retrieval import available

        loading = st.empty()
        loading.html('<div role="status" class="preparing">Menyiapkan koleksi Nusa Citra...</div>')
        try:
            catalog()
            available()
            st.session_state.loaded = True
        finally:
            loading.empty()

    {"beranda": home, "galeri": gallery, "cari": search,
     "evaluasi": evaluation, "tentang": about}[page].render()
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Data belum bisa ditampilkan. {exc}")
footer()
