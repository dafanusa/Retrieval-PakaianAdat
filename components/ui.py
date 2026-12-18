import base64
import io
from html import escape

import streamlit as st
from PIL import Image, ImageOps

from services.catalog import ROOT, catalog
from services.retrieval import Query

ASSETS = ROOT / "assets"
PAGES = {"beranda": "Beranda", "cari": "Pencarian Citra", "galeri": "Galeri Budaya",
         "evaluasi": "Evaluasi Model", "tentang": "Tentang"}
ICONS = {
    "search": "M21 21l-5-5 M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0",
    "grid": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    "arrow": "M4 12h16m-6-6 6 6-6 6",
    "menu": "M3 5h18M3 12h18M3 19h18",
    "upload": "M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5",
    "scan": "M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5m0-4h18M8 9V6m8 3V6m-8 9v3m8-3v3",
    "image": "M3 3h18v18H3z M3 17l5-5 4 4 3-3 6 6 M16 8a1 1 0 1 1-2 0 1 1 0 0 1 2 0",
    "pin": "M19 9c0 5-7 12-7 12S5 14 5 9a7 7 0 1 1 14 0 M14 9a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    "chip": "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
    "layers": "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
    "close": "M5 5l14 14M19 5 5 19",
}


def icon(name):
    return f'<svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="{ICONS[name]}"/></svg>'


def mark():
    petals = "".join(f'<path transform="rotate({i*45} 24 24)" d="M24 1 Q14 14 24 21 Q34 14 24 1Z" fill="{"#700B23" if i%2 else "#C9A45C"}"/>' for i in range(8))
    return f'<svg viewBox="0 0 48 48" aria-hidden="true">{petals}<circle cx="24" cy="24" r="3" fill="#C9A45C"/></svg>'


def button(label, action, style="cta", symbol=""):
    return f'<button class="{style}" data-action="{action}">{icon(symbol) if symbol else ""}{label}</button>'


def b64(raw):
    return base64.b64encode(raw).decode()


@st.cache_data(show_spinner=False, max_entries=400)
def photo(row, size=680):
    item = catalog().by_id[row]
    with Image.open(item.path) as im:
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        ImageOps.exif_transpose(im).convert("RGB").save(buf, "JPEG", quality=89)
    return "data:image/jpeg;base64," + b64(buf.getvalue())


def picks():
    db = catalog().by_id
    chosen = [3493, 2895, 2396, 11, 3393, 1886, 710, 2399, 2888, 5, 1881, 0]
    return list(dict.fromkeys([i for i in chosen if i in db] + list(db)[:12]))[:12]


def navigate(action):
    ss = st.session_state
    if action in PAGES:
        st.query_params["halaman"] = action
    elif action.startswith(("use:", "sample:")):
        row = int(action.split(":")[1])
        item = catalog().by_id[row]
        ss.query = Query(item.path.read_bytes(), row)
        ss.result = None
        ss.upload_id = ss.get("upload_id", 0) + 1
        st.query_params["halaman"] = "cari"
    elif action.startswith("page:"):
        ss.gallery_page = int(action.split(":")[1])


component = st.components.v2.component(
    "nusa_citra", html='<div class="nc"></div>',
    js=(ASSETS / "actions.js").read_text(encoding="utf8"), isolate_styles=False)


def block(key, html):
    def on_action():
        navigate(st.session_state[key].action)
    component(key=key, data=html, on_action_change=on_action)


@st.cache_data(show_spinner=False)
def font_styles():
    css = ""
    for family, font in [("Playfair", "playfair-display"), ("Jakarta", "plus-jakarta-sans")]:
        data = b64((ASSETS / "fonts" / (font + ".woff2")).read_bytes())
        css += f'@font-face{{font-family:{family};src:url(data:font/woff2;base64,{data});font-weight:100 900;font-display:swap}}'
    return css


def header(page):
    css = "".join((ASSETS / f).read_text(encoding="utf8") for f in ("style.css", "mobile.css"))
    st.html("<style>" + css + font_styles() + "</style>")
    links = "".join(button(v, k, "active" if page == k else "") for k, v in PAGES.items())
    block("navbar", f"""<div class="navbar"><div class="wrap flex">
      {button(mark() + 'NUSA CITRA', 'beranda', 'brand')}
      <nav>{links}</nav>
      {button('Mulai Pencarian', 'cari', 'cta', 'search')}
      <button class="toggle" aria-label="Menu" aria-expanded="false">{icon('menu')}</button>
    </div></div><div class="nav-space"></div>""")


def footer():
    links = "".join(button(v, k, "link") for k, v in PAGES.items())
    block("footer", f"""<footer><div class="wrap">
      <div class="foot"><div>{button(mark()+'NUSA CITRA','beranda','brand')}
      <p>Menjelajahi kekayaan budaya Indonesia<br>melalui kecerdasan buatan.</p></div>
      <div><strong>Navigasi</strong>{links}</div>
      <div><strong>Tim pengembang</strong><p>Rizqullah Atsir Dafa Childyasa Nusa<br>
      Ayesha Fahrelia Ningrum</p><p>Informatika · Universitas Muhammadiyah Malang</p></div></div>
      <div class="copy">© 2026 Nusa Citra · Temu Kembali Citra</div></div></footer>""")


def title(tag, text, sub):
    st.html(f'<div class="intro"><div class="eyebrow">{tag}</div><h1>{text}</h1><p>{sub}</p></div>')


def cards(rows, matches=None):
    out = []
    for n, row in enumerate(rows):
        item = catalog().by_id[row]
        label = escape(item.label)
        info = escape(item.region)
        badge = score = ""
        if matches:
            value = matches[n].score
            info += f" · Kemiripan {value:.2%}"
            badge = f'<span class="rank">#{n+1}</span>'
            score = f'<div class="track"><i style="width:{max(value,0):.2%}"></i></div>'
        out.append(f"""<article>{badge}
          <button class="art" data-detail="{label}" data-id="{row}" data-extra="{info}" aria-label="Detail {label}">
          <img loading="lazy" alt="Busana {label}" src="{photo(row)}"><span>Lihat detail</span></button>
          <div class="meta"><h3>{label}</h3><small>{info}</small>{score}
          {button('Cari yang Serupa',f'use:{row}','more','search')}</div></article>""")
    return f"""<div class="cards">{''.join(out)}</div>
       <dialog aria-label="Detail gambar"><button class="close" aria-label="Tutup">{icon('close')}</button>
       <img alt=""><h3></h3><small></small>{button('Cari yang Serupa','cari','cta','search')}</dialog>"""
