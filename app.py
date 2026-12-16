import html
import io
import os
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import qrcode
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# Page Config & Theme Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="BATIKVERSE — Cultural Analytics & Heritage Batik Tegalan",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&display=swap');
    h1, h2, h3, h4, .angka {font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.01em;}
    .kepala {border-bottom: 3px solid #1f2a44; padding-bottom: .8rem; margin-bottom: 1rem;}
    .kepala h1 {font-size: 2.1rem; padding: 0; color: #1f2a44;}
    .kepala p {margin: .2rem 0 0; color: #5b6170;}
    .ringkas {font-size: 1.35rem; line-height: 1.6; max-width: 46rem; margin: .8rem 0 1.4rem;}
    .angka {font-size: 1.7rem; font-weight: 700; color: #a63a2b;}
    .badge-ok, .badge-warn, .badge-kik {padding: 2px 8px; border-radius: 4px; font-size: .8rem; border: 1px solid currentColor;}
    .badge-ok {color: #2f6b47;} .badge-warn {color: #a63a2b;} .badge-kik {color: #1f2a44;}
    .motif {font-size: 2.4rem; font-weight: 700; color: #1f2a44; line-height: 1.15;}
    .info {color: #5b6170; margin: .2rem 0 1rem;}
    .cerita {font-size: 1.15rem; line-height: 1.75; max-width: 40rem; margin-bottom: 1.4rem;}
    .hampa {color: #8a8f9a; font-style: italic;}
    .warna {display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 1.4rem; font-size: .8rem;}
    .warna i {display: block; width: 64px; height: 40px; border: 1px solid #0002; margin-bottom: 4px;}
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


MOTIFS_CSV = os.path.join(DATA_DIR, "batik_tegalan_motifs.csv")
SOURCES_CSV = os.path.join(DATA_DIR, "batik_tegalan_sources.csv")


@st.cache_data(ttl=60)
def load_data(motifs_mtime: float, sources_mtime: float):
    motifs_df = pd.read_csv(MOTIFS_CSV)
    sources_df = pd.read_csv(SOURCES_CSV)
    motifs_df["status_filosofi"] = motifs_df["kelengkapan_filosofi"].map(
        {1: "Terdokumentasi", 0: "Belum Terdokumentasi"}
    )
    motifs_df["status_sejarah"] = motifs_df["kelengkapan_sejarah"].map(
        {1: "Terdokumentasi", 0: "Belum Terdokumentasi"}
    )
    return motifs_df, sources_df


_data_version = (os.path.getmtime(MOTIFS_CSV), os.path.getmtime(SOURCES_CSV))
df_all, df_sources = load_data(*_data_version)


@st.cache_resource
def build_retriever(_df: pd.DataFrame, cache_key):
    corpus = (
        _df["nama_motif"] + " | "
        + _df["kategori_utama"] + " | "
        + _df["unsur_visual"] + " | "
        + _df["filosofi_id"] + " | "
        + _df["sejarah_asal"] + " | "
        + _df["sentra_terkait"] + " | "
        + _df["status_kik_dgip"]
    ).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2))
    mat = vec.fit_transform(corpus)
    return vec, mat


vectorizer, tfidf_matrix = build_retriever(df_all, _data_version)


def make_qr_png(url_text: str) -> bytes:
    qr = qrcode.QRCode(version=1, box_size=8, border=2)
    qr.add_data(url_text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#2b1d12", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------
# Sidebar Controls & Filters (Interactivity Requirement)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### Saring motif")
    lang = st.radio("Bahasa Katalog / Catalog Language", ["Indonesia", "English"], horizontal=True)

    kat_opts = sorted(df_all["kategori_utama"].unique().tolist())
    sel_kat = st.multiselect("Kategori Motif", kat_opts, default=[], placeholder="Semua")

    vis_opts = sorted(df_all["unsur_visual"].unique().tolist())
    sel_vis = st.multiselect("Unsur Visual", vis_opts, default=[], placeholder="Semua")

    fil_opts = ["Terdokumentasi", "Belum Terdokumentasi"]
    sel_fil = st.multiselect("Status Filosofi", fil_opts, default=[], placeholder="Semua")

    kik_opts = sorted(df_all["status_kik_dgip"].unique().tolist())
    sel_kik = st.multiselect("Status KIK DJKI", kik_opts, default=[], placeholder="Semua")

    if "tingkat_validasi_sumber" in df_all.columns:
        val_opts = sorted(df_all["tingkat_validasi_sumber"].unique().tolist())
        sel_val = st.multiselect("Tingkat Validasi Sumber", val_opts, default=[], placeholder="Semua")
    else:
        sel_val = None

    st.divider()
    base_url = st.text_input(
        "Base URL Aplikasi (untuk QR Code)",
        value="https://ahmadbaihq-batikverse-tegal-app-vi71av.streamlit.app",
        help="Ganti dengan URL Streamlit Anda setelah deploy agar QR Code langsung mengarah ke katalog motif.",
    )
    st.caption(
        "Sumber: Jurnal Wicara Undip (2025), Publicomm UPS Tegal (2025), DJKI Kemenkumham RI, & Portal Pemkab/Pemkot Tegal. "
        "Data pengrajin dianonimkan ke level sentra."
    )

df_filt = df_all[
    df_all["kategori_utama"].isin(sel_kat or kat_opts)
    & df_all["unsur_visual"].isin(sel_vis or vis_opts)
    & df_all["status_filosofi"].isin(sel_fil or fil_opts)
    & df_all["status_kik_dgip"].isin(sel_kik or kik_opts)
    & (df_all["tingkat_validasi_sumber"].isin(sel_val or val_opts) if sel_val is not None else True)
].copy()

# ---------------------------------------------------------
# Header Hero
# ---------------------------------------------------------
st.markdown(
    '<div class="kepala"><h1>Batikverse Tegalan</h1>'
    '<p>Seberapa lengkap cerita di balik motif batik Tegal sudah tercatat?</p></div>',
    unsafe_allow_html=True,
)

# Read optional QR query param (?motif=BT-01)
query_motif = st.query_params.get("motif", None)
if query_motif and query_motif in df_all["motif_id"].values:
    st.info(f"🔗 Tautan QR terdeteksi untuk motif **{query_motif}**. Buka tab **Katalog & QR Heritage** untuk melihat detail lengkapnya.")

if df_filt.empty:
    st.warning("Tidak ada motif yang cocok dengan kombinasi filter saat ini. Silakan perlonggar filter di sidebar.")
    st.stop()

# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------
tab_dash, tab_cat, tab_ai, tab_data = st.tabs([
    "Dashboard",
    "Katalog & QR Heritage",
    "Tanya Data",
    "Metode & Sumber",
])

# =========================================================
# TAB 1: CULTURAL ANALYTICS DASHBOARD
# =========================================================
with tab_dash:
    total_m = len(df_filt)
    n_fil = int(df_filt["kelengkapan_filosofi"].sum())
    n_sej = int(df_filt["kelengkapan_sejarah"].sum())
    cnt_kik = int(df_filt["kelengkapan_tercatat_kik"].sum())
    avg_ikdb = df_filt["ikdb_skor_persen"].mean()

    st.markdown(
        f'<div class="ringkas">Dari <span class="angka">{total_m}</span> motif, '
        f'<span class="angka">{n_fil}</span> sudah punya catatan filosofi, '
        f'<span class="angka">{n_sej}</span> punya catatan sejarah, dan '
        f'<span class="angka">{cnt_kik}</span> tercatat di KIK DJKI. '
        f'Rata-rata kelengkapan dokumentasi (IKDB) <span class="angka">{avg_ikdb:.1f}%</span>.</div>',
        unsafe_allow_html=True,
    )

    NILA, MERAH, SOGAN, KOSONG = "#1f2a44", "#a63a2b", "#a8743a", "#e4e2dc"
    CFG = {"displayModeBar": False}

    def rapikan(fig, tinggi):
        fig.update_layout(
            height=tinggi, margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
        )
        fig.update_xaxes(showgrid=False, title=None)
        fig.update_yaxes(showgrid=False, title=None)
        st.plotly_chart(fig, width="stretch", config=CFG)

    kiri, kanan = st.columns([1.25, 1], gap="large")

    with kiri:
        st.subheader("Peta celah tiap motif")
        st.caption("Kotak gelap berarti sudah tercatat, kotak pucat berarti masih kosong.")
        ind = {
            "kelengkapan_nama_kategori": "Nama", "kelengkapan_sejarah": "Sejarah",
            "kelengkapan_filosofi": "Filosofi", "kelengkapan_sumber_ilmiah": "Sumber",
            "kelengkapan_tercatat_kik": "KIK",
        }
        peta = df_filt.sort_values(["ikdb_skor_persen", "motif_id"], ascending=[False, True])
        z = peta[list(ind)].values
        fig = go.Figure(go.Heatmap(
            z=z, x=list(ind.values()), y=peta["nama_motif"], zmin=0, zmax=1,
            colorscale=[[0, KOSONG], [1, NILA]], showscale=False, xgap=4, ygap=4,
            customdata=[["tercatat" if v else "kosong" for v in r] for r in z],
            hovertemplate="%{y}<br>%{x}: %{customdata}<extra></extra>",
        ))
        fig.update_xaxes(side="top")
        fig.update_yaxes(autorange="reversed", dtick=1)
        rapikan(fig, max(220, 24 * total_m + 60))

    with kanan:
        st.subheader("Kelengkapan per kategori")
        kat = df_filt.groupby("kategori_utama")["ikdb_skor_persen"].mean().sort_values()
        fig = go.Figure(go.Bar(
            x=kat.values, y=kat.index, orientation="h", marker_color=SOGAN,
            text=[f"{v:.1f}%" for v in kat.values], textposition="outside",
        ))
        fig.update_xaxes(range=[0, 118], visible=False)
        fig.update_yaxes(automargin=True)
        rapikan(fig, 200)

        st.subheader("Status filosofi")
        g = df_filt.groupby(["kategori_utama", "status_filosofi"]).size().reset_index(name="jumlah")
        fig = px.bar(g, y="kategori_utama", x="jumlah", color="status_filosofi", orientation="h", text="jumlah",
                     color_discrete_map={"Terdokumentasi": NILA, "Belum Terdokumentasi": MERAH})
        fig.update_yaxes(automargin=True)
        rapikan(fig, 230)

        st.subheader("Unsur visual")
        vis = df_filt["unsur_visual"].value_counts().sort_values()
        fig = go.Figure(go.Bar(x=vis.values, y=vis.index, orientation="h", marker_color=NILA,
                               text=vis.values, textposition="auto"))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(automargin=True)
        rapikan(fig, 60 + 34 * len(vis))

    st.subheader("Yang perlu dikerjakan")
    kosong = df_filt[df_filt["kelengkapan_filosofi"] == 0]["nama_motif"].tolist()
    if kosong:
        st.markdown(f"**Gali filosofi {len(kosong)} motif lewat wawancara pengrajin:** {', '.join(kosong)}.")
    if total_m > cnt_kik:
        st.markdown(f"**Telusuri dan ajukan pencatatan KIK** untuk {total_m - cnt_kik} motif yang belum tercatat spesifik di DJKI.")
    st.markdown("**Pasang label QR di sentra batik** agar pengunjung bisa membaca cerita motif langsung dari kainnya.")

    with st.expander("Lihat tabel prioritas lengkap"):
        cols = ["nama_motif", "kategori_utama", "status_filosofi", "status_sejarah", "status_kik_dgip", "ikdb_skor_persen"]
        st.dataframe(df_filt.sort_values(["ikdb_skor_persen", "motif_id"])[cols], width="stretch", hide_index=True,
                     column_config={
                         "nama_motif": "Motif", "kategori_utama": "Kategori", "status_filosofi": "Filosofi",
                         "status_sejarah": "Sejarah", "status_kik_dgip": "KIK DJKI",
                         "ikdb_skor_persen": st.column_config.ProgressColumn("IKDB", min_value=0, max_value=100, format="%.0f%%"),
                     })

# =========================================================
# TAB 2: DIGITAL HERITAGE CATALOG & QR CODE
# =========================================================
with tab_cat:
    nama = dict(zip(df_filt["motif_id"], df_filt["nama_motif"]))
    ids = list(nama)
    sel_id = st.selectbox("Cari motif", ids, index=ids.index(query_motif) if query_motif in ids else 0,
                          format_func=lambda i: f"{nama[i]} ({i})")
    row = df_filt[df_filt["motif_id"] == sel_id].iloc[0]
    en = lang == "English"
    e = lambda k: html.escape(str(row[k]))

    utama, samping = st.columns([2.4, 1], gap="large")
    with utama:
        st.markdown(f'<div class="motif">{e("nama_motif")}</div>'
                    f'<div class="info">{e("kategori_utama")}, {e("unsur_visual")}</div>', unsafe_allow_html=True)
        img_url = "" if pd.isna(row.get("image_url")) else str(row.get("image_url", "")).strip()
        if img_url.startswith("http"):
            foto_src = "" if pd.isna(row.get("sumber_foto")) else str(row.get("sumber_foto", "")).strip()
            st.image(
                img_url,
                width=420,
                caption=f"{'Photo source' if en else 'Sumber foto'}: {foto_src}" if foto_src else None,
            )
        else:
            no_foto = (
                "Verified motif photo is not yet available in open official archives."
                if en
                else "Foto motif terverifikasi belum tersedia di arsip resmi terbuka."
            )
            st.markdown(f'<div class="hampa" style="margin-bottom:1rem;">{no_foto}</div>', unsafe_allow_html=True)
        HEX = {"sogan": "#8b5a2b", "biru": "#27477a", "merah bata": "#a4492f", "merah": "#8e2a22",
               "kuning": "#d3a53a", "hijau": "#3d6b4f", "cokelat": "#6b4a32", "hitam": "#1c1b1f",
               "putih": "#f4f1e8", "gelap": "#27242c"}
        chips = ""
        for w in re.split(r",|&", str(row["pewarnaan_khas"])):
            kode = next((v for k, v in HEX.items() if k in w.lower()), None)
            if kode:
                chips += f'<div><i style="background:{kode}"></i>{html.escape(w.strip())}</div>'
        st.markdown(f'<div class="warna">{chips}</div>', unsafe_allow_html=True)
        st.caption("Signature colors (screen approximation)" if en else "Warna khas (perkiraan tampilan di layar)")

        def cerita(judul, teks, ada):
            kosong = "Not yet documented in open sources." if en else "Belum ada catatan di sumber terbuka. Perlu ditanyakan ke pengrajin."
            isi = html.escape(str(teks)) if ada else f'<span class="hampa">{kosong}</span>'
            st.subheader(judul)
            st.markdown(f'<div class="cerita">{isi}</div>', unsafe_allow_html=True)

        cerita("Philosophy" if en else "Filosofi", row["filosofi_en" if en else "filosofi_id"], row["kelengkapan_filosofi"] == 1)
        cerita("Origin (in Indonesian)" if en else "Asal-usul", row["sejarah_asal"], row["kelengkapan_sejarah"] == 1)
        st.caption(f'{"Source" if en else "Sumber"}: {row["sumber_verifikasi"]}')

    with samping:
        url = f"{base_url.rstrip('/')}/?motif={row['motif_id']}"
        qr_bytes = make_qr_png(url)
        st.image(qr_bytes, width=200)
        st.download_button("Unduh QR", qr_bytes, file_name=f"QR_{row['motif_id']}.png", mime="image/png")
        st.caption(url)
        st.divider()
        for label, key in [("Sentra", "sentra_terkait"), ("Status KIK", "status_kik_dgip"), ("Validasi sumber", "tingkat_validasi_sumber")]:
            st.markdown(f"**{label}**  \n{row.get(key, '-')}")
        st.progress(int(row["ikdb_skor_persen"]), text=f"Kelengkapan dokumentasi {row['ikdb_skor_persen']:.0f}%")

# =========================================================
# TAB 3: AI CULTURAL & INSIGHT ASSISTANT (GROUNDED RAG)
# =========================================================
with tab_ai:
    st.subheader("Tanya soal batik Tegalan")
    st.caption("Jawaban dicari dari dataset (TF-IDF, scikit-learn), tidak dikarang. Pencarian mencakup semua motif, tanpa filter samping.")

    def isi_tanya(q):
        st.session_state["tanya"] = q

    contoh = ["Apa filosofi Beras Mawur?", "Motif mana yang filosofinya masih kosong?",
              "Motif mana yang tercatat KIK DJKI?", "Kategori mana yang IKDB-nya terendah?"]
    for kol, q in zip(st.columns(len(contoh)), contoh):
        kol.button(q, on_click=isi_tanya, args=(q,), width="stretch")
    user_q = st.text_input("Pertanyaanmu", key="tanya", placeholder="Contoh: makna motif Semut Runtung")

    if user_q.strip():
        q_low = user_q.lower()
        # Analytical intent routing + TF-IDF motif retrieval
        if any(k in q_low for k in ["belum terdokumentasi", "kosong", "gap", "kurang"]):
            missing = df_all[df_all["kelengkapan_filosofi"] == 0][["motif_id", "nama_motif", "kategori_utama", "ikdb_skor_persen"]]
            st.markdown(f"Ada **{len(missing)} motif** (dari {len(df_all)}) yang filosofinya masih berstatus `Belum Terdokumentasi` di sumber terbuka:")
            st.dataframe(missing, width="stretch", hide_index=True)
        elif any(k in q_low for k in ["ikdb", "terendah", "tertinggi", "kategori mana", "ringkas"]):
            cat_summary = df_all.groupby("kategori_utama")[["ikdb_skor_persen", "kelengkapan_filosofi", "kelengkapan_sejarah"]].mean().round(2)
            cat_summary["ikdb_skor_persen"] = cat_summary["ikdb_skor_persen"].astype(str) + "%"
            st.markdown("Rata-rata per kategori:")
            st.dataframe(cat_summary, width="stretch")
        elif any(k in q_low for k in ["kik", "djki", "hki", "tercatat"]):
            kik_df = df_all[df_all["kelengkapan_tercatat_kik"] == 1][["motif_id", "nama_motif", "kategori_utama", "sumber_verifikasi"]]
            st.markdown(f"{len(kik_df)} dari {len(df_all)} motif tercatat spesifik di KIK DJKI:")
            st.dataframe(kik_df, width="stretch", hide_index=True)

        # Grounded TF-IDF retrieval over verified motifs
        q_vec = vectorizer.transform([user_q])
        sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
        top_idx = sims.argsort()[::-1][:3]
        if sims[top_idx[0]] > 0.05:
            st.markdown("Motif yang paling berkaitan:")
            for idx in top_idx:
                if sims[idx] <= 0.04:
                    continue
                m = df_all.iloc[idx]
                with st.expander(f"{m['nama_motif']} ({m['kategori_utama']})", expanded=(idx == top_idx[0])):
                    if m["kelengkapan_filosofi"] == 1:
                        st.write(f"**Filosofi (ID):** {m['filosofi_id']}")
                        st.write(f"**Philosophy (EN):** {m['filosofi_en']}")
                    else:
                        st.warning("Filosofi motif ini berstatus **Belum Terdokumentasi** pada basis data terverifikasi. ")
                    st.write(f"**Sejarah/Asal:** {m['sejarah_asal']}")
                    st.write(f"**Status KIK:** {m['status_kik_dgip']} | **IKDB:** {m['ikdb_skor_persen']:.0f}%")
                    st.caption(f"Sumber: {m['sumber_verifikasi']}")
        else:
            st.info("Pertanyaan tidak menemukan kecocokan langsung pada basis pengetahuan Batik Tegalan terverifikasi. Silakan sebutkan nama motif (mis. Beras Mawur, Tumbar Bolong, Ciprat) atau kata kunci analitik (IKDB, KIK).")

# =========================================================
# TAB 4: DATASET, METODOLOGI IKDB & SUMBER
# =========================================================
with tab_data:
    st.subheader("Cara menghitung kelengkapan (IKDB)")
    st.markdown("""
Tiap motif dicek pada lima hal. Masing-masing bernilai 20%.

| Indikator | Dihitung bila |
|---|---|
| Nama dan kategori | keduanya teridentifikasi jelas |
| Filosofi | maknanya dikutip dari jurnal, KIK DJKI, atau portal resmi Pemda/RRI |
| Sejarah | asal-usulnya ada di sumber primer atau resmi |
| Tercatat KIK | tercatat spesifik di pangkalan data KIK DJKI |
| Sumber ilmiah | punya rujukan ber-DOI, KIK DJKI, atau portal pemerintah |

IKDB adalah indeks pembanding buatan proyek ini, bukan standar resmi. Bobotnya disamakan agar mudah diperiksa ulang.
Data pengrajin hanya ditampilkan sampai tingkat sentra, tanpa nama atau kontak pribadi.
""")
    st.subheader("Data")
    with st.expander(f"Dataset motif ({len(df_filt)} baris)"):
        st.dataframe(df_filt, width="stretch", hide_index=True)
    st.download_button("Unduh CSV", df_filt.to_csv(index=False).encode("utf-8-sig"),
                       file_name="batik_tegalan_motifs_filtered.csv", mime="text/csv")
    st.subheader("Sumber rujukan")
    st.dataframe(df_sources, width="stretch", hide_index=True)
