from itertools import zip_longest

import streamlit as st

from components.ui import block, button, cards, title
from services.catalog import catalog


def render():
    db = catalog()
    title("Koleksi Nusantara", "Galeri Budaya", "Pilih foto untuk melihat detail atau mencari busana serupa.")
    a, b, c = st.columns([2, 1, 1])
    text = a.text_input("Cari daerah", placeholder="Ketik nama daerah…", icon=":material/search:")
    region = b.selectbox("Wilayah", ["Semua wilayah"] + sorted({i.region for i in db.by_id.values()}))
    labels = sorted({i.label for i in db.by_id.values() if region == "Semua wilayah" or i.region == region})
    category = c.selectbox("Kategori", ["Semua kategori"] + labels)
    ss = st.session_state
    if ss.get("filters") != (text, region, category):
        ss.filters, ss.gallery_page = (text, region, category), 1
    groups = {label: [] for label in labels if text.strip().casefold() in label.casefold()
              and category in ("Semua kategori", label)}
    for i, item in db.by_id.items():
        if item.label in groups:
            groups[item.label].append(i)
    rows = [i for batch in zip_longest(*groups.values()) for i in batch if i is not None]
    if not rows:
        st.info("Tidak ada foto yang cocok. Coba nama daerah atau wilayah lain.")
        return
    total = (len(rows)+11)//12
    page = max(1, min(total, ss.get("gallery_page", 1)))
    start = (page-1)*12
    prev = button("Sebelumnya", f"page:{page-1}", "more") if page > 1 else ""
    nxt = button("Selanjutnya", f"page:{page+1}", "more") if page < total else ""
    count = f"{len(rows):,}".replace(",", ".")
    block("collection", f"""<div class="count">{count} foto · Halaman {page} dari {total}</div>
      {cards(rows[start:start+12])}
      <div class="pager">{prev}<span>{page} / {total}</span>{nxt}</div>""")