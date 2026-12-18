from html import escape

from components.ui import block, button, cards, icon, photo, picks
from services.catalog import catalog
from services.retrieval import available, CLASSIC


def render():
    db = catalog()
    selection = picks()
    portraits = ""
    for n, row in enumerate(selection[:3]):
        label = escape(db.by_id[row].label)
        portraits += f"""<button aria-label="Lihat {label}" data-action="use:{row}"
          class="portrait" data-pos="{n}" data-label="{label}">
          <img src="{photo(row, 910)}" alt="Busana adat {label}"></button>"""
    stats = [("image", f"{len(db.rows):,}".replace(",", "."), "Citra koleksi"),
             ("pin", len(db.categories), "Kategori daerah"),
             ("layers", len(CLASSIC) + len(available()), "Metode pencarian"),
             ("chip", len(available()), "Model galeri")]
    figures = "".join(f'<div>{icon(key)}<div><strong>{v}</strong><small>{desc}</small></div></div>'
                      for key, v, desc in stats)
    steps = [("upload", "Unggah gambar", "Pilih foto busana dari perangkatmu atau coba contoh dari koleksi."),
             ("scan", "Analisis kemiripan", "Sistem membandingkan ciri visual foto dengan ribuan gambar dalam koleksi."),
             ("grid", "Temukan hasil", "Lihat busana paling serupa, daerah asal, dan skor kemiripannya.")]
    flow = "".join(f'<div><div class="step">{icon(key)}<b>0{i}</b></div><h3>{label}</h3><p>{desc}</p></div>'
                   for i, (key, label, desc) in enumerate(steps, 1))
    block("home", f"""
    <div class="hero"><div class="wrap hero-inner">
      <div class="headline">
        <div class="eyebrow">Teknologi &amp; Warisan Budaya</div>
        <h1>Temukan Keindahan<br>Busana Adat<br><em>Nusantara</em></h1>
        <p>Jelajahi kekayaan pakaian adat Indonesia melalui pencarian visual. Unggah foto dan temukan busana tradisional yang paling mirip.</p>
        <div class="actions">
          {button('Mulai Pencarian','cari','cta gold','search')}
          {button('Jelajahi Galeri','galeri','cta outline','grid')}
        </div>
      </div>
      <div class="showcase">
        <div class="arches">{portraits}</div>
        <div class="carousel"><button aria-label="Sebelumnya" data-slide="-1">{icon('arrow')}</button>
          <span class="current" aria-live="polite">{escape(db.by_id[selection[0]].label)}</span>
          <button aria-label="Selanjutnya" data-slide="1">{icon('arrow')}</button></div>
        <div class="dots"><span class="lit"></span><span></span><span></span></div>
      </div>
    </div></div>
    <div class="stats"><div class="wrap">{figures}</div></div>
    <div class="wrap section center">
      <div class="eyebrow">Cara kerja</div><h2>Tiga Langkah Mengenal Busana</h2>
      <div class="steps">{flow}</div>
    </div>
    <div class="ivory"><div class="wrap section">
      <div class="eyebrow">Pilihan Nusantara</div>
      <div class="flex"><h2>Koleksi Budaya</h2>{button('Lihat Semua Koleksi'+icon('arrow'),'galeri','more')}</div>
      {cards(selection[3:7])}
    </div></div>
    <div class="wrap section center tech"><div class="eyebrow">Teknologi</div>
       <h2>Bagaimana foto dibandingkan?</h2>
       <p>Content-Based Image Retrieval (CBIR) mencari kemiripan dari isi gambar. Kamu bisa membandingkan warna, tekstur, dan bentuk atau memakai pola visual yang dipelajari model deep learning.</p>
       {button('Pelajari Metodologi'+icon('arrow'),'tentang','more')}
    </div>""")