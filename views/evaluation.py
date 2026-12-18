import numpy as np
import streamlit as st

from components.ui import title
from services.catalog import REPORT, catalog, split
from services.retrieval import FUSION, NAMES, available, classic, embedding


@st.cache_data(show_spinner=False)
def evaluate():
    """Notebook cell 18, including AP@5 normalized by hits in the first 5."""
    from services.handcrafted import DEFAULT_WEIGHTS
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    train, test = split()
    db = catalog()
    names = db.categories
    labels = np.array([db.by_id[i].label if i in db.by_id else "" for i in range(len(db.labels))])
    truth = labels[test]
    results, breakdown = [], {}
    for key in [*available(), FUSION]:
        if key == FUSION:
            data = classic().feature_norm
            scores = sum(w * (data[f][test] @ data[f][train].T)
                         for f, w in DEFAULT_WEIGHTS.items() if w)
        else:
            e = embedding(key)
            scores = e[test] @ e[train].T
        ranked = labels[train[np.argsort(-scores, axis=1)]]
        hit = ranked == truth[:, None]
        top = hit[:, :5]
        discount = 1 / np.log2(np.arange(2, 7))
        ideal = (np.arange(5) < hit.sum(axis=1, keepdims=True)) @ discount
        ap = (top * top.cumsum(axis=1) / np.arange(1, 6)).sum(axis=1) / top.sum(axis=1).clip(1)
        predicted = ranked[:, 0]
        prec, recall, f1, count = precision_recall_fscore_support(
            truth, predicted, labels=names, zero_division=0)
        metrics = {"mAP@5": ap.mean(), "MRR": (1/(1+hit.argmax(axis=1))).mean(),
                   **{f"P@{k}": hit[:, :k].mean() for k in (1,5,10)},
                   "nDCG@5": ((top @ discount)/ideal).mean(), "F1 makro": f1.mean()}
        results.append({"Metode": NAMES[key], **{k: round(v*100, 2) for k, v in metrics.items()}})
        breakdown[NAMES[key]] = ({"Daerah": names, "Foto uji": count, "Presisi (%)": prec*100,
                                  "Recall (%)": recall*100, "F1 (%)": f1*100},
                                 confusion_matrix(truth, predicted, labels=names))
    return results, breakdown


def render():
    import pandas as pd
    import plotly.express as px

    title("Hasil penelitian", "Evaluasi Model", "Bandingkan metode pencarian dengan data uji dan galeri latih yang sama.")
    with st.spinner("Menghitung metrik dari indeks lokal…"):
        rows, detail = evaluate()
    train, test = split()
    st.caption(f"{len(test)} foto uji · {len(train)} foto latih · Pembagian bertingkat 80/10/10, seed 42. "
               "Baris tersembunyi dan citra yang tidak valid disaring setelah pembagian.")
    method = st.selectbox("Metode untuk rincian evaluasi", list(detail))
    stats = next(r for r in rows if r["Metode"] == method)
    metrics = [k for k in stats if k != "Metode"]
    st.html('<div class="metrics">' + "".join(f'<div>{k}<b>{stats[k]:.2f}%</b></div>'
                                              for k in metrics) + "</div>")
    st.caption("mAP@5 mengikuti notebook dan dibagi jumlah hit pada lima hasil pertama. "
               "F1 makro memakai label foto peringkat pertama sebagai prediksi.")
    metric = st.selectbox("Bandingkan metrik", metrics)
    df = pd.DataFrame(rows)
    fig = px.bar(df, y="Metode", x=metric, orientation="h", text_auto=".2f", range_x=[0, 110],
                 color="Metode", color_discrete_sequence=["#700b23","#c9a45c","#931b3a","#987135","#480817"])
    fig.update_layout(showlegend=False, margin=dict(t=8, l=0, r=0, b=0), height=340,
                      xaxis_title=metric+" (%)", yaxis_title=None, yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.dataframe(df, hide_index=True)
    with st.expander("Evaluasi per kategori dan matriks kebingungan"):
        table, matrix = detail[method]
        st.dataframe(pd.DataFrame(table).round(2), hide_index=True)
        fig = px.imshow(matrix, x=table["Daerah"], y=table["Daerah"],
                        labels={"x":"Prediksi","y":"Asal","color":"Jumlah"},
                        color_continuous_scale=["#faf7f2", "#c9a45c", "#700b23"], aspect="auto")
        fig.update_layout(height=610, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with st.expander("Arsip eksperimen fitur buatan tangan"):
        st.write("Laporan awal dari data/metrics.json mencakup pembagian data yang berbeda. Nilai arsip dipisahkan dari evaluasi lokal.")
        for key, label in [("models_comparison", "Perbandingan metode (%)"),
                           ("validation_ablation", "Validasi bobot fusi"),
                           ("top_provinces_f1", "Lima kategori F1 tertinggi")]:
            st.write(label)
            st.dataframe(pd.DataFrame(REPORT[key]), hide_index=True)