import io
import os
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
    .main {background-color: #faf7f2;}
    .hero-box {
        background: linear-gradient(135deg, #2b1d12 0%, #5c3a21 60%, #8c5a32 100%);
        color: #fff9f0;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.0rem;
        border-left: 6px solid #d4a359;
    }
    .hero-title {font-size: 1.75rem; font-weight: 800; margin-bottom: 0.2rem;}
    .hero-sub {font-size: 0.98rem; opacity: 0.92; margin: 0;}
    .kpi-card {
        background: #ffffff;
        padding: 1rem 1.1rem;
        border-radius: 12px;
        border: 1px solid #e7dfd3;
        box-shadow: 0 2px 6px rgba(43,29,18,0.04);
        min-height: 118px;
    }
    .kpi-label {font-size: 0.82rem; color: #6e5a49; font-weight: 600; text-transform: uppercase;}
    .kpi-value {font-size: 1.65rem; color: #2b1d12; font-weight: 800; margin: 0.15rem 0;}
    .kpi-note {font-size: 0.78rem; color: #8c5a32;}
    .insight-card {
        background: #fffdf9;
        color: #2b1d12;
        border-left: 4px solid #8c5a32;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.6rem;
        border-top: 1px solid #efe7da;
        border-right: 1px solid #efe7da;
        border-bottom: 1px solid #efe7da;
    }
    .rec-card {
        background: #f4f8f4;
        color: #1b2e1e;
        border-left: 4px solid #2e6f40;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.6rem;
        border-top: 1px solid #dce8dc;
        border-right: 1px solid #dce8dc;
        border-bottom: 1px solid #dce8dc;
    }
    .badge-ok {background:#e6f4ea; color:#1e7e34; padding:2px 8px; border-radius:12px; font-size:0.78rem; font-weight:700;}
    .badge-warn {background:#fdecea; color:#b71c1c; padding:2px 8px; border-radius:12px; font-size:0.78rem; font-weight:700;}
    .badge-kik {background:#e8f0fe; color:#174ea6; padding:2px 8px; border-radius:12px; font-size:0.78rem; font-weight:700;}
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
    st.markdown("### 🎛️ Filter & Pengaturan")
    lang = st.radio("Bahasa Katalog / Catalog Language", ["Indonesia", "English"], horizontal=True)

    kat_opts = sorted(df_all["kategori_utama"].unique().tolist())
    sel_kat = st.multiselect("Kategori Motif", kat_opts, default=kat_opts)

    vis_opts = sorted(df_all["unsur_visual"].unique().tolist())
    sel_vis = st.multiselect("Unsur Visual", vis_opts, default=vis_opts)

    fil_opts = ["Terdokumentasi", "Belum Terdokumentasi"]
    sel_fil = st.multiselect("Status Filosofi", fil_opts, default=fil_opts)

    kik_opts = sorted(df_all["status_kik_dgip"].unique().tolist())
    sel_kik = st.multiselect("Status KIK DJKI", kik_opts, default=kik_opts)

    if "tingkat_validasi_sumber" in df_all.columns:
        val_opts = sorted(df_all["tingkat_validasi_sumber"].unique().tolist())
        sel_val = st.multiselect("Tingkat Validasi Sumber", val_opts, default=val_opts)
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
    df_all["kategori_utama"].isin(sel_kat)
    & df_all["unsur_visual"].isin(sel_vis)
    & df_all["status_filosofi"].isin(sel_fil)
    & df_all["status_kik_dgip"].isin(sel_kik)
    & (df_all["tingkat_validasi_sumber"].isin(sel_val) if sel_val is not None else True)
].copy()

# ---------------------------------------------------------
# Header Hero
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🧵 BATIKVERSE — Digital Heritage & Cultural Analytics Batik Tegalan</div>
        <p class="hero-sub">
            Subtema: Pariwisata dan Budaya • Pendekatan: <b>Data → Informasi → Insight → Solusi</b> •
            Mengukur Kesiapan Digitalisasi &amp; Perlindungan Kekayaan Intelektual Komunal (KIK) Batik Tegalan
        </p>
    </div>
    """,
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
    "📊 Cultural Analytics Dashboard",
    "🏺 Katalog & QR Heritage",
    "🤖 AI Cultural & Insight Assistant",
    "📚 Dataset, Metodologi IKDB & Sumber",
])

# =========================================================
# TAB 1: CULTURAL ANALYTICS DASHBOARD
# =========================================================
with tab_dash:
    # KPI Row
    total_m = len(df_filt)
    pct_fil = df_filt["kelengkapan_filosofi"].mean() * 100
    pct_sej = df_filt["kelengkapan_sejarah"].mean() * 100
    cnt_kik = int(df_filt["kelengkapan_tercatat_kik"].sum())
    pct_kik = df_filt["kelengkapan_tercatat_kik"].mean() * 100
    avg_ikdb = df_filt["ikdb_skor_persen"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Motif Teranalisis</div>'
            f'<div class="kpi-value">{total_m} / {len(df_all)}</div>'
            f'<div class="kpi-note">{df_filt["kategori_utama"].nunique()} kategori utama</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Rata-rata Skor IKDB</div>'
            f'<div class="kpi-value">{avg_ikdb:.1f}%</div>'
            f'<div class="kpi-note">Indeks Kelengkapan Dokumentasi Budaya</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Filosofi Terverifikasi</div>'
            f'<div class="kpi-value">{pct_fil:.1f}%</div>'
            f'<div class="kpi-note">{int(df_filt["kelengkapan_filosofi"].sum())} motif lengkap • Sejarah: {pct_sej:.1f}%</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Tercatat KIK DJKI</div>'
            f'<div class="kpi-value">{cnt_kik} ({pct_kik:.1f}%)</div>'
            f'<div class="kpi-note">{total_m - cnt_kik} motif belum tercatat spesifik</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Visualisasi Analitik Dokumentasi Budaya")
    col_v1, col_v2 = st.columns(2)

    # Visualization 1: Distribusi Motif & Kelengkapan Filosofi per Kategori
    with col_v1:
        grp1 = (
            df_filt.groupby(["kategori_utama", "status_filosofi"])
            .size()
            .reset_index(name="jumlah")
        )
        fig1 = px.bar(
            grp1,
            x="kategori_utama",
            y="jumlah",
            color="status_filosofi",
            barmode="stack",
            text="jumlah",
            title="1. Motif & Status Filosofi per Kategori",
            color_discrete_map={"Terdokumentasi": "#2e6f40", "Belum Terdokumentasi": "#c94a38"},
            labels={"kategori_utama": "", "jumlah": "Jumlah Motif", "status_filosofi": ""},
        )
        fig1.update_layout(
            height=400,
            margin=dict(t=68, b=40, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        fig1.update_xaxes(tickangle=-12)
        st.plotly_chart(fig1, width="stretch")

    # Visualization 2: Rata-rata IKDB per Kategori
    with col_v2:
        grp2 = (
            df_filt.groupby("kategori_utama")["ikdb_skor_persen"]
            .mean()
            .reset_index()
            .sort_values("ikdb_skor_persen", ascending=True)
        )
        fig2 = px.bar(
            grp2,
            x="ikdb_skor_persen",
            y="kategori_utama",
            orientation="h",
            text=grp2["ikdb_skor_persen"].round(1).astype(str) + "%",
            title="2. Rata-rata Skor IKDB per Kategori (%)",
            color="ikdb_skor_persen",
            color_continuous_scale="YlOrBr",
            range_x=[0, 108],
            labels={"ikdb_skor_persen": "Skor IKDB (%)", "kategori_utama": ""},
        )
        fig2.update_traces(textposition="outside")
        fig2.update_layout(height=400, margin=dict(t=68, b=40, l=20, r=30), coloraxis_showscale=False)
        st.plotly_chart(fig2, width="stretch")

    col_v3, col_v4 = st.columns(2)

    # Visualization 3: Unsur Visual & Kategori
    with col_v3:
        grp3 = df_filt.groupby(["unsur_visual", "kategori_utama"]).size().reset_index(name="jumlah")
        fig3 = px.bar(
            grp3,
            y="unsur_visual",
            x="jumlah",
            color="kategori_utama",
            orientation="h",
            text="jumlah",
            title="3. Komposisi Unsur Visual Batik Tegalan",
            color_discrete_sequence=["#5c3a21", "#b07d3c", "#2b5c8f"],
            labels={"unsur_visual": "", "jumlah": "Jumlah Motif", "kategori_utama": ""},
        )
        fig3.update_layout(
            height=430,
            margin=dict(t=65, b=80, l=20, r=20),
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0),
        )
        st.plotly_chart(fig3, width="stretch")

    # Visualization 4: Matriks Kelengkapan 5 Indikator IKDB per Kategori
    with col_v4:
        ind_cols = {
            "kelengkapan_nama_kategori": "Nama/Kat.",
            "kelengkapan_sejarah": "Sejarah",
            "kelengkapan_filosofi": "Filosofi",
            "kelengkapan_sumber_ilmiah": "Sumber",
            "kelengkapan_tercatat_kik": "KIK DJKI",
        }
        heat_df = df_filt.groupby("kategori_utama")[list(ind_cols.keys())].mean() * 100
        heat_df = heat_df.rename(columns=ind_cols)
        fig4 = px.imshow(
            heat_df.round(1),
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale="YlGnBu",
            zmin=0,
            zmax=100,
            title="4. Kesenjangan 5 Indikator Dokumentasi (%)",
            labels=dict(x="Komponen", y="", color="%"),
        )
        fig4.update_xaxes(dtick=1, tickangle=-15)
        fig4.update_layout(height=430, margin=dict(t=65, b=80, l=20, r=20))
        st.plotly_chart(fig4, width="stretch")

    # Dynamic Insights & Recommendations
    st.markdown("#### 💡 Insight Utama & Rekomendasi Berbasis Data")
    ins_col, rec_col = st.columns(2)

    with ins_col:
        st.markdown("**Temuan Utama (Otomatis dari Dataset Aktif)**")
        cat_ikdb = df_filt.groupby("kategori_utama")["ikdb_skor_persen"].mean()
        lowest_cat = cat_ikdb.idxmin()
        lowest_val = cat_ikdb.min()
        highest_cat = cat_ikdb.idxmax()
        highest_val = cat_ikdb.max()
        missing_fil_df = df_filt[df_filt["kelengkapan_filosofi"] == 0]
        top_vis = df_filt["unsur_visual"].value_counts().idxmax()
        top_vis_cnt = int(df_filt["unsur_visual"].value_counts().max())

        st.markdown(
            f'<div class="insight-card"><b>Insight 1 — Paradoks Dokumentasi:</b> Kategori <b>{lowest_cat}</b> '
            f'memiliki skor IKDB rata-rata terendah (<b>{lowest_val:.1f}%</b>) dibanding <b>{highest_cat}</b> '
            f'(<b>{highest_val:.1f}%</b>). Terdapat <b>{len(missing_fil_df)} motif</b> yang namanya sudah tercatat '
            f'dalam inventaris literatur tetapi filosofinya belum terdokumentasi di sumber terbuka.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="insight-card"><b>Insight 2 — Kesenjangan Pencatatan KIK DJKI:</b> Dari <b>{total_m} motif</b> '
            f'teranalisis, baru <b>{cnt_kik} motif ({pct_kik:.1f}%)</b> yang terlacak spesifik pada pencatatan Kekayaan '
            f'Intelektual Komunal (KIK) DJKI, menyisakan <b>{total_m - cnt_kik} motif</b> rentan terhadap klaim komersial pihak luar.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="insight-card"><b>Insight 3 — Identitas Ekologis Pesisir:</b> Unsur visual didominasi oleh '
            f'<b>{top_vis}</b> (<b>{top_vis_cnt} motif</b>, {top_vis_cnt/total_m*100:.1f}%), mencerminkan kuatnya '
            f'kearifan lokal agraris dan pesisir Tegal di luar pakem geometris keraton.</div>',
            unsafe_allow_html=True,
        )

    with rec_col:
        st.markdown("**Rekomendasi Solusi Terarah**")
        gap_names = ", ".join(missing_fil_df["nama_motif"].head(5).tolist()) if not missing_fil_df.empty else "Seluruh motif terfilter sudah lengkap"
        st.markdown(
            f'<div class="rec-card"><b>Rekomendasi 1 — Prioritas Wawancara Lapangan Berbasis Gap IKDB:</b> '
            f'Tim peneliti/Dinas Kebudayaan sebaiknya memprioritaskan verifikasi filosofi bersama maestro sentra Bengle &amp; '
            f'Kalinyamat pada motif ber-IKDB rendah, khususnya: <i>{gap_names}</i>.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="rec-card"><b>Rekomendasi 2 — Akselerasi Pendaftaran KIK &amp; Indikasi Geografis:</b> '
            f'Gunakan dataset terverifikasi ini sebagai lampiran pengajuan KIK kolektif dan Indikasi Geografis (IG) '
            f'untuk <b>{total_m - cnt_kik} motif</b> yang belum tercatat spesifik di DJKI.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="rec-card"><b>Rekomendasi 3 — Adopsi Label QR Heritage Dwibahasa di Sentra IKM:</b> '
            'Pasang QR Code dari modul Katalog BATIKVERSE pada kemasan kain ~150+ IKM binaan Tegal untuk mengedukasi '
            'wisatawan domestik/mancanegara sekaligus mengumpulkan analitik minat pengunjung secara nyata.</div>',
            unsafe_allow_html=True,
        )

    # Gap prioritization table
    st.markdown("#### 📋 Daftar Prioritas Digitalisasi Motif (Diurutkan dari IKDB Terendah)")
    prio_cols = [
        "motif_id", "nama_motif", "kategori_utama", "unsur_visual",
        "status_filosofi", "status_sejarah", "status_kik_dgip",
        "tingkat_validasi_sumber", "ikdb_skor_persen"
    ]
    prio_cols = [c for c in prio_cols if c in df_filt.columns]
    prio_df = df_filt[prio_cols].sort_values(["ikdb_skor_persen", "motif_id"])
    st.dataframe(prio_df, width="stretch", hide_index=True)

# =========================================================
# TAB 2: DIGITAL HERITAGE CATALOG & QR CODE
# =========================================================
with tab_cat:
    st.markdown("#### 🏺 Katalog Digital Motif Batik Tegalan & Generator QR Heritage")
    motif_names = df_filt["motif_id"] + " — " + df_filt["nama_motif"]
    default_idx = 0
    if query_motif:
        matches = [i for i, val in enumerate(df_filt["motif_id"]) if val == query_motif]
        if matches:
            default_idx = matches[0]

    selected_label = st.selectbox("Pilih Motif Batik Tegalan", motif_names.tolist(), index=default_idx)
    sel_id = selected_label.split(" — ")[0]
    row = df_filt[df_filt["motif_id"] == sel_id].iloc[0]

    left_c, right_c = st.columns([2.2, 1.0])
    with left_c:
        st.markdown(f"### {row['nama_motif']} (`{row['motif_id']}`)")
        badges = (
            f'<span class="badge-ok">{row["kategori_utama"]}</span> '
            f'<span class="badge-kik">{row["status_kik_dgip"]}</span> '
        )
        if row["kelengkapan_filosofi"] == 1:
            badges += f'<span class="badge-ok">IKDB: {row["ikdb_skor_persen"]:.0f}%</span>'
        else:
            badges += f'<span class="badge-warn">IKDB: {row["ikdb_skor_persen"]:.0f}% (Perlu Verifikasi Lapangan)</span>'
        st.markdown(badges, unsafe_allow_html=True)
        st.write("")

        if lang == "Indonesia":
            st.markdown(
                f"**Unsur Visual:** {row['unsur_visual']}  \n"
                f"**Pewarnaan Khas:** {row['pewarnaan_khas']}  \n"
                f"**Sentra Terkait (Anonim):** {row['sentra_terkait']}  \n"
                f"**Tingkat Validasi:** {row.get('tingkat_validasi_sumber', '-')}"
            )
            st.markdown("**Filosofi & Makna Budaya:**")
            if row["kelengkapan_filosofi"] == 1:
                st.success(row["filosofi_id"])
            else:
                st.warning("Belum terdokumentasi secara memadai pada sumber publik terbuka. Menjadi prioritas wawancara pengrajin sentra Tegal.")
            st.markdown("**Sejarah & Asal-Usul:**")
            st.info(row["sejarah_asal"] if row["kelengkapan_sejarah"] == 1 else "Belum terdokumentasi pada sumber publik terbuka.")
            st.markdown(f"**Sumber Verifikasi:** `{row['sumber_verifikasi']}`")
        else:
            st.markdown(f"**Visual Element:** {row['unsur_visual']}  \n**Signature Palette:** {row['pewarnaan_khas']}  \n**Artisan Cluster (Anonymized):** {row['sentra_terkait']}")
            st.markdown("**Cultural Philosophy & Meaning:**")
            if row["kelengkapan_filosofi"] == 1:
                st.success(row["filosofi_en"])
            else:
                st.warning("Not yet documented in open verified literature. Prioritized for field verification with Tegal batik artisans.")
            st.markdown("**Origin & Context (Indonesian Archive Note):**")
            st.info(row["sejarah_asal"] if row["kelengkapan_sejarah"] == 1 else "Not yet documented in open sources.")
            st.markdown(f"**Verified Source:** `{row['sumber_verifikasi']}`")

    with right_c:
        qr_target_url = f"{base_url.rstrip('/')}/?motif={row['motif_id']}"
        qr_bytes = make_qr_png(qr_target_url)
        st.image(qr_bytes, caption=f"QR Heritage {row['motif_id']} — {row['nama_motif']}", width=220)
        st.code(qr_target_url, language=None)
        st.download_button(
            label="⬇️ Unduh QR Code (PNG)",
            data=qr_bytes,
            file_name=f"QR_{row['motif_id']}_{row['nama_motif'].replace(' ', '_')}.png",
            mime="image/png",
        )

# =========================================================
# TAB 3: AI CULTURAL & INSIGHT ASSISTANT (GROUNDED RAG)
# =========================================================
with tab_ai:
    st.markdown("#### 🤖 AI Cultural & Insight Assistant (*Grounded Retrieval*)")
    st.caption(
        "Asisten berbasis retrieval TF-IDF (*scikit-learn*) yang menjawab **hanya dari dataset terverifikasi** "
        "dan analitik IKDB aktual—tidak mengarang filosofi atau angka fiktif."
    )

    sample_qs = [
        "Apa filosofi motif Beras Mawur?",
        "Motif apa saja yang belum terdokumentasi filosofinya?",
        "Jelaskan makna motif Tumbar Bolong dan Semut Runtung",
        "Kategori mana yang skor IKDB-nya paling rendah?",
        "Motif mana yang sudah tercatat KIK DJKI?",
    ]
    chosen_sample = st.selectbox("Contoh pertanyaan cepat:", ["(Tulis pertanyaan sendiri di bawah)"] + sample_qs)
    user_q = st.text_input(
        "Ajukan pertanyaan seputar Batik Tegalan atau hasil analitik:",
        value="" if chosen_sample.startswith("(") else chosen_sample,
        placeholder="Misal: Apa makna motif Tahu Aci dan Teh Poci?",
    )

    if user_q.strip():
        q_low = user_q.lower()
        # Analytical intent routing + TF-IDF motif retrieval
        if any(k in q_low for k in ["belum terdokumentasi", "kosong", "gap", "kurang"]):
            missing = df_all[df_all["kelengkapan_filosofi"] == 0][["motif_id", "nama_motif", "kategori_utama", "ikdb_skor_persen"]]
            st.markdown(f"**Jawaban Analitik Dataset:** Terdapat **{len(missing)} motif** (dari {len(df_all)}) yang filosofinya masih berstatus `Belum Terdokumentasi` di sumber terbuka:")
            st.dataframe(missing, width="stretch", hide_index=True)
        elif any(k in q_low for k in ["ikdb", "terendah", "tertinggi", "kategori mana", "ringkas"]):
            cat_summary = df_all.groupby("kategori_utama")[["ikdb_skor_persen", "kelengkapan_filosofi", "kelengkapan_sejarah"]].mean().round(2)
            cat_summary["ikdb_skor_persen"] = cat_summary["ikdb_skor_persen"].astype(str) + "%"
            st.markdown("**Ringkasan Analitik IKDB per Kategori (Data Nyata):**")
            st.dataframe(cat_summary, width="stretch")
        elif any(k in q_low for k in ["kik", "djki", "hki", "tercatat"]):
            kik_df = df_all[df_all["kelengkapan_tercatat_kik"] == 1][["motif_id", "nama_motif", "kategori_utama", "sumber_verifikasi"]]
            st.markdown(f"**Motif Tercatat Spesifik KIK DJKI ({len(kik_df)} dari {len(df_all)} motif):**")
            st.dataframe(kik_df, width="stretch", hide_index=True)

        # Grounded TF-IDF retrieval over verified motifs
        q_vec = vectorizer.transform([user_q])
        sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
        top_idx = sims.argsort()[::-1][:3]
        if sims[top_idx[0]] > 0.05:
            st.markdown("**Referensi Motif Terverifikasi yang Paling Relevan:**")
            for idx in top_idx:
                if sims[idx] <= 0.04:
                    continue
                m = df_all.iloc[idx]
                with st.expander(f"{m['nama_motif']} ({m['kategori_utama']}) — Skor Kemiripan: {sims[idx]:.2f}", expanded=(idx == top_idx[0])):
                    if m["kelengkapan_filosofi"] == 1:
                        st.write(f"**Filosofi (ID):** {m['filosofi_id']}")
                        st.write(f"**Philosophy (EN):** {m['filosofi_en']}")
                    else:
                        st.warning("Filosofi motif ini berstatus **Belum Terdokumentasi** pada basis data terverifikasi. AI tidak akan mengarang penjelasan.")
                    st.write(f"**Sejarah/Asal:** {m['sejarah_asal']}")
                    st.write(f"**Status KIK:** {m['status_kik_dgip']} | **IKDB:** {m['ikdb_skor_persen']:.0f}%")
                    st.caption(f"Sumber: {m['sumber_verifikasi']}")
        else:
            st.info("Pertanyaan tidak menemukan kecocokan langsung pada basis pengetahuan Batik Tegalan terverifikasi. Silakan sebutkan nama motif (mis. Beras Mawur, Tumbar Bolong, Ciprat) atau kata kunci analitik (IKDB, KIK).")

# =========================================================
# TAB 4: DATASET, METODOLOGI IKDB & SUMBER
# =========================================================
with tab_data:
    st.markdown("#### 📚 Metodologi Indeks Kelengkapan Dokumentasi Budaya (IKDB)")
    st.latex(r"IKDB = \frac{\sum_{j=1}^{5} I_j}{5} \times 100\%")
    st.markdown(
        """
        Setiap motif dievaluasi secara objektif menggunakan **5 indikator biner** ($I_j \\in \\{0, 1\\}$, masing-masing berbobot setara **20%**):
        1. **`kelengkapan_nama_kategori` ($I_1$):** Bernilai `1` bila nama motif dan klasifikasi kategori utamanya teridentifikasi jelas.
        2. **`kelengkapan_filosofi` ($I_2$):** Bernilai `1` **hanya** apabila penjelasan makna filosofis dikutip langsung dari jurnal ilmiah, Pangkalan Data KIK DJKI, atau portal resmi Pemda/RRI (bukan ekstrapolasi makna umum atau berstatus *Belum Terdokumentasi*).
        3. **`kelengkapan_sejarah` ($I_3$):** Bernilai `1` **hanya** bila konteks sejarah/asal-usul penciptaan terdokumentasi di sumber primer/resmi (sekadar klasifikasi inventaris tetap bernilai `0`).
        4. **`kelengkapan_tercatat_kik` ($I_4$):** Bernilai `1` bila terlacak tercatat spesifik pada Pangkalan Data KIK DJKI (`kikomunal-indonesia.dgip.go.id`).
        5. **`kelengkapan_sumber_ilmiah` ($I_5$):** Bernilai `1` bila memiliki rujukan primer ber-DOI, KIK DJKI, atau portal resmi pemerintah (`tegalkota.go.id`).

        **Keterbatasan & Transparansi Metodologis:** IKDB merupakan **indeks operasional komparatif** (bukan standar baku Kemendikbud/UNESCO) dengan pembobotan setara agar mudah diaudit ulang; penimbangan bobot ahli dapat disesuaikan pada pengembangan lanjutan bersama Dinas Kebudayaan dan pengrajin.

        **Catatan Etika & Privasi:** Mengikuti *Guidebook AI & Coding Dashboard Challenge 2026*, seluruh data pengrajin dianonimkan ke tingkat sentra (`Sentra Bengle`, `Sentra Kota Tegal`, dll.) tanpa menampilkan nama pribadi, nomor telepon, atau alamat rumah.
        """
    )

    st.markdown("#### 🗂️ Eksplorasi Dataset Motif (`batik_tegalan_motifs.csv`)")
    st.dataframe(df_filt, width="stretch", hide_index=True)
    st.download_button(
        "⬇️ Unduh Dataset Motif Terfilter (CSV)",
        data=df_filt.to_csv(index=False).encode("utf-8-sig"),
        file_name="batik_tegalan_motifs_filtered.csv",
        mime="text/csv",
    )

    st.markdown("#### 🔗 Daftar Sumber Ilmiah & Portal Resmi (`batik_tegalan_sources.csv`)")
    st.dataframe(df_sources, width="stretch", hide_index=True)
