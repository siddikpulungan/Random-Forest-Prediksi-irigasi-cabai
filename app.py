import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Irigasi Cabai | Random Forest",
                   page_icon="🌶️", layout="wide")

FITUR = ["kelembaban_tanah", "suhu"]
MERAH = "#E5484D"
HIJAU = "#30A46C"
BIRU = "#3E63DD"

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.hero {
    background: linear-gradient(120deg, #1f7a4d 0%, #3E63DD 100%);
    color: white; padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1rem;
}
.hero h1 {margin: 0; font-size: 1.8rem; color: white;}
.hero p {margin: .3rem 0 0 0; opacity: .92;}
.hasil {
    padding: 1.1rem 1.3rem; border-radius: 14px; border-left: 8px solid;
    margin-bottom: .8rem;
}
.hasil h2 {margin: 0 0 .3rem 0; font-size: 1.5rem;}
.hasil p {margin: 0; opacity: .85;}
div[data-testid="stMetric"] {
    background: rgba(128,128,128,.08); padding: .8rem 1rem; border-radius: 12px;
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================ MODEL ============================
@st.cache_resource
def latih_model():
    data = pd.read_csv("dataset/data_irigasi_besar.csv")
    X, y = data[FITUR], data["kebutuhan_irigasi"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=100, max_depth=7, min_samples_leaf=10, random_state=42
    )
    model.fit(X_train, y_train)
    return model, data, X_test, y_test


@st.cache_data
def peta_probabilitas(_model):
    xs = np.linspace(10, 85, 120)
    ys = np.linspace(22, 40, 120)
    xx, yy = np.meshgrid(xs, ys)
    grid = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=FITUR)
    z = _model.predict_proba(grid)[:, 1].reshape(xx.shape)
    return xs, ys, z


@st.cache_data
def jalankan_simulasi(_model, awal, durasi, jeda, batas, langkah, ambang, seed):
    rng = np.random.default_rng(seed)
    kel, pompa_sisa, cooldown = float(awal), 0, 0
    baris = []
    for t in range(langkah):
        kel -= rng.uniform(0.5, 2.0)
        if pompa_sisa > 0:
            kel += rng.uniform(4, 7)
            pompa_sisa -= 1
        kel = min(max(kel, 10), 85)
        suhu = 36 - 0.12 * kel + rng.normal(0, 1.0)
        p = _model.predict_proba(
            pd.DataFrame([[kel, suhu]], columns=FITUR))[0][1]

        if kel >= batas:
            pompa_sisa = 0
            alasan = "tanah sudah basah"
        elif pompa_sisa > 0:
            alasan = "sedang menyiram"
        elif cooldown > 0:
            alasan = "jeda"
        elif p >= ambang:
            pompa_sisa = durasi
            cooldown = durasi + jeda
            alasan = "model: butuh irigasi"
        else:
            alasan = "model: tidak butuh"
        if cooldown > 0:
            cooldown -= 1

        baris.append({"langkah": t, "kelembaban": kel, "suhu": suhu,
                      "p_butuh": p, "pompa": int(pompa_sisa > 0),
                      "alasan": alasan})
    return pd.DataFrame(baris)


model, data, X_test, y_test = latih_model()

# ============================ SIDEBAR ============================
st.session_state.setdefault("kel", 45.0)
st.session_state.setdefault("suhu", 30.0)


def pasang(kel, suhu):
    st.session_state.kel = kel
    st.session_state.suhu = suhu


with st.sidebar:
    st.header("🎛️ Input")
    st.caption("Contoh cepat:")
    c1, c2, c3 = st.columns(3)
    c1.button("Kering", on_click=pasang, args=(25.0, 33.0), width="stretch")
    c2.button("Batas", on_click=pasang, args=(44.0, 32.0), width="stretch")
    c3.button("Basah", on_click=pasang, args=(65.0, 28.0), width="stretch")

    kelembaban = st.slider("Kelembaban tanah (%)", 10.0, 85.0, key="kel", step=0.5)
    suhu = st.slider("Suhu udara (°C)", 22.0, 40.0, key="suhu", step=0.5)
    st.divider()
    ambang = st.slider(
        "Ambang keputusan", 0.1, 0.9, 0.5, 0.05,
        help="Siram jika probabilitas 'butuh' ≥ ambang. Ambang lebih rendah "
             "= lebih jarang melewatkan tanaman kering, tetapi lebih banyak alarm palsu.")
    st.caption("Model: Random Forest (100 pohon, max_depth 7, min_samples_leaf 10), "
               "dilatih dari 800 baris data simulasi.")

# ============================ HEADER ============================
st.markdown(
    """
<div class="hero">
  <h1>🌶️ Prediksi Kebutuhan Irigasi Tanaman Cabai</h1>
  <p>Random Forest dengan masukan kelembaban tanah dan suhu udara.
  Rencana implementasi: ESP32 + sensor kapasitif + DHT22.</p>
</div>
""",
    unsafe_allow_html=True,
)
st.warning(
    "**Data simulasi.** Model dilatih dari data buatan untuk menguji alur kerja. "
    "Hasilnya bukan dasar penyiraman tanaman sungguhan dan bukan hasil penelitian.",
    icon="⚠️",
)

tab_pred, tab_batas, tab_kinerja, tab_pompa, tab_data = st.tabs(
    ["🔮 Prediksi", "🗺️ Batas keputusan", "📊 Kinerja model",
     "🚰 Simulasi pompa", "🗂️ Data"]
)

# ============================ TAB 1: PREDIKSI ============================
with tab_pred:
    baru = pd.DataFrame([[kelembaban, suhu]], columns=FITUR)
    p_butuh = float(model.predict_proba(baru)[0][1])
    butuh = p_butuh >= ambang
    warna = MERAH if butuh else HIJAU

    kiri, kanan = st.columns([1.2, 1])
    with kiri:
        judul = "💧 Butuh irigasi" if butuh else "✅ Tidak butuh irigasi"
        saran = ("Kondisi mengarah ke kering. Pompa direkomendasikan menyala, "
                 "dengan durasi dan jeda yang dibatasi pengaman."
                 if butuh else
                 "Kelembaban masih mencukupi untuk kondisi ini. Pompa tetap mati.")
        st.markdown(
            f'<div class="hasil" style="border-left-color:{warna};'
            f'background:{warna}1A"><h2>{judul}</h2><p>{saran}</p></div>',
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Kelembaban tanah", f"{kelembaban:.1f} %")
        m2.metric("Suhu udara", f"{suhu:.1f} °C")
        m3.metric("Ambang", f"{ambang:.2f}")
        if abs(p_butuh - ambang) < 0.15:
            st.info("Input ini dekat dengan batas keputusan, jadi model kurang yakin. "
                    "Pada kondisi seperti ini pengaman dan pengamatan manual lebih penting.")
    with kanan:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p_butuh * 100,
            number={"suffix": "%", "font": {"size": 44}},
            title={"text": "Probabilitas butuh irigasi"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": warna},
                "steps": [
                    {"range": [0, ambang * 100], "color": "rgba(48,164,108,0.18)"},
                    {"range": [ambang * 100, 100], "color": "rgba(229,72,77,0.18)"},
                ],
                "threshold": {"line": {"color": "#888", "width": 3},
                              "thickness": 0.85, "value": ambang * 100},
            },
        ))
        fig.update_layout(height=290, margin=dict(t=60, b=10, l=30, r=30),
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

# ============================ TAB 2: BATAS KEPUTUSAN ============================
with tab_batas:
    xs, ys, z = peta_probabilitas(model)
    cuplikan = data.sample(min(500, len(data)), random_state=1)

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=xs, y=ys, z=z, zmin=0, zmax=1, opacity=0.55,
        colorscale=[[0, HIJAU], [0.5, "#F5D90A"], [1, MERAH]],
        colorbar=dict(title="P(butuh)"), hoverinfo="skip"))
    fig.add_trace(go.Contour(
        x=xs, y=ys, z=z, showscale=False, hoverinfo="skip",
        contours=dict(start=ambang, end=ambang, size=1, coloring="none"),
        line=dict(color="white", width=3), name="Ambang"))
    for kelas, nama, w in [(0, "Tidak butuh (data)", HIJAU), (1, "Butuh (data)", MERAH)]:
        d = cuplikan[cuplikan["kebutuhan_irigasi"] == kelas]
        fig.add_trace(go.Scatter(
            x=d["kelembaban_tanah"], y=d["suhu"], mode="markers", name=nama,
            marker=dict(color=w, size=5, opacity=0.7,
                        line=dict(color="white", width=0.4))))
    fig.add_trace(go.Scatter(
        x=[kelembaban], y=[suhu], mode="markers", name="Input kamu",
        marker=dict(symbol="star", size=20, color="black",
                    line=dict(color="white", width=2))))
    fig.update_layout(
        height=520, xaxis_title="Kelembaban tanah (%)", yaxis_title="Suhu udara (°C)",
        legend=dict(orientation="h", y=-0.15), margin=dict(t=20),
        paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Garis putih = batas keputusan pada ambang yang dipilih. Di kelembaban "
               "sekitar 40 sampai 50%, batasnya bergeser menurut suhu, sesuai aturan "
               "yang dipakai membuat data simulasi.")

# ============================ TAB 3: KINERJA ============================
with tab_kinerja:
    proba_uji = model.predict_proba(X_test)[:, 1]
    pred = (proba_uji >= ambang).astype(int)

    a, b, c, d = st.columns(4)
    a.metric("Akurasi", f"{accuracy_score(y_test, pred):.3f}")
    b.metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.3f}")
    c.metric("Recall (butuh)", f"{recall_score(y_test, pred):.3f}")
    d.metric("F1", f"{f1_score(y_test, pred):.3f}")
    st.caption(f"Dihitung pada {len(y_test)} data uji simulasi dengan ambang {ambang:.2f}. "
               "Pada data simulasi ini, sekitar 8% label sengaja diacak, jadi akurasi "
               "tidak bisa mendekati 100%.")

    kolA, kolB = st.columns(2)
    with kolA:
        cm = confusion_matrix(y_test, pred)
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Prediksi 0", "Prediksi 1"], y=["Sebenarnya 0", "Sebenarnya 1"],
            text=cm, texttemplate="%{text}", textfont={"size": 24},
            colorscale=[[0, "rgba(62,99,221,0.05)"], [1, BIRU]], showscale=False))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="Confusion matrix", height=340,
                          margin=dict(t=50, b=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with kolB:
        pentingnya = pd.Series(model.feature_importances_, index=["Kelembaban tanah", "Suhu"])
        fig = go.Figure(go.Bar(
            x=pentingnya.values, y=pentingnya.index, orientation="h",
            marker_color=[BIRU, "#F76B15"], text=[f"{v:.2f}" for v in pentingnya.values],
            textposition="outside"))
        fig.update_layout(title="Kepentingan fitur", height=340,
                          xaxis=dict(range=[0, 1]), margin=dict(t=50, b=20),
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

    ambang_uji = np.arange(0.05, 0.96, 0.05)
    prec = [precision_score(y_test, proba_uji >= t, zero_division=0) for t in ambang_uji]
    rec = [recall_score(y_test, proba_uji >= t) for t in ambang_uji]
    f1s = [f1_score(y_test, proba_uji >= t) for t in ambang_uji]
    fig = go.Figure()
    for nama, nilai, w in [("Precision", prec, BIRU), ("Recall", rec, MERAH), ("F1", f1s, HIJAU)]:
        fig.add_trace(go.Scatter(x=ambang_uji, y=nilai, mode="lines+markers",
                                 name=nama, line=dict(color=w, width=3)))
    fig.add_vline(x=ambang, line_dash="dash", line_color="gray")
    fig.update_layout(title="Pengaruh ambang terhadap precision dan recall", height=360,
                      xaxis_title="Ambang keputusan", yaxis_title="Nilai",
                      yaxis=dict(range=[0, 1.02]), margin=dict(t=50),
                      paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Menurunkan ambang menaikkan recall (lebih sedikit tanaman kering terlewat) "
               "dengan mengorbankan precision (lebih banyak air terbuang).")

# ============================ TAB 4: SIMULASI POMPA ============================
with tab_pompa:
    st.markdown("Simulasi tanah mengering dan model memutuskan kapan pompa menyala, "
                "dengan **tiga pengaman** yang berjalan di luar model.")
    s1, s2, s3, s4 = st.columns(4)
    awal = s1.slider("Kelembaban awal (%)", 30, 80, 60)
    durasi = s2.slider("Durasi pompa (langkah)", 1, 6, 3)
    jeda = s3.slider("Jeda minimum (langkah)", 0, 20, 8)
    batas = s4.slider("Batas basah (%)", 55, 85, 70)
    s5, s6 = st.columns(2)
    langkah = s5.slider("Panjang simulasi (langkah)", 60, 300, 150)
    seed = s6.number_input("Seed acak", 0, 9999, 42)

    sim = jalankan_simulasi(model, awal, durasi, jeda, batas, langkah, ambang, int(seed))

    fig = go.Figure()
    mulai = None
    for t, aktif in zip(sim["langkah"], sim["pompa"]):
        if aktif and mulai is None:
            mulai = t
        if not aktif and mulai is not None:
            fig.add_vrect(x0=mulai - 0.5, x1=t - 0.5, fillcolor=BIRU, opacity=0.25, line_width=0)
            mulai = None
    if mulai is not None:
        fig.add_vrect(x0=mulai - 0.5, x1=langkah, fillcolor=BIRU, opacity=0.25, line_width=0)
    fig.add_trace(go.Scatter(x=sim["langkah"], y=sim["kelembaban"], mode="lines",
                             name="Kelembaban tanah", line=dict(color=HIJAU, width=3)))
    fig.add_hline(y=batas, line_dash="dash", line_color=MERAH,
                  annotation_text="Batas basah", annotation_position="top left")
    fig.update_layout(height=400, xaxis_title="Langkah (1 langkah = 1 satuan waktu)",
                      yaxis_title="Kelembaban tanah (%)", margin=dict(t=20),
                      paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Area biru = pompa menyala.")

    n_nyala = int((sim["pompa"].diff().fillna(sim["pompa"]) == 1).sum())
    r1, r2, r3 = st.columns(3)
    r1.metric("Jumlah penyiraman", n_nyala)
    r2.metric("Langkah pompa menyala", int(sim["pompa"].sum()))
    r3.metric("Kelembaban rata-rata", f"{sim['kelembaban'].mean():.1f} %")

    with st.expander("Lihat log keputusan"):
        st.dataframe(sim.round(2), width="stretch", height=300)

# ============================ TAB 5: DATA ============================
with tab_data:
    st.markdown("Data simulasi yang dipakai melatih model "
                "(`dataset/data_irigasi_besar.csv`).")
    k1, k2, k3 = st.columns(3)
    k1.metric("Jumlah baris", len(data))
    k2.metric("Label 'butuh'", int(data["kebutuhan_irigasi"].sum()))
    k3.metric("Label 'tidak butuh'", int((data["kebutuhan_irigasi"] == 0).sum()))
    st.dataframe(data, width="stretch", height=360)
    st.download_button("⬇️ Unduh CSV", data.to_csv(index=False).encode("utf-8"),
                       file_name="data_irigasi_simulasi.csv", mime="text/csv")

st.divider()
st.caption("Proyek tugas akhir | Random Forest + ESP32 | Seluruh angka di aplikasi ini "
           "berasal dari data simulasi.")
