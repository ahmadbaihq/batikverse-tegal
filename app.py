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
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&display=swap');
    h1, h2, h3, h4, .angka {font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.01em;}
    .kepala {border-bottom: 3px solid #1f2a44; padding-bottom: .8rem; margin-bottom: 1rem;}
    .kepala h1 {font-size: 2.1rem; padding: 0; color: #1f2a44;}
    .kepala p {margin: .2rem 0 0; color: #5b6170;}
    .ringkas {font-size: 1.35rem; line-height: 1.6; max-width: 46rem; margin: .8rem 0 1.4rem;}
    .angka {font-size: 1.7rem; font-weight: 700; color: #a63a2b;}
    .badge-ok, .badge-warn, .badge-kik {padding: 2px 8px; border-radius: 4px; font-size: .8rem; border: 1px solid currentColor;}
    .badge-ok {color: #2f6b47;} .badge-warn {color: #a63a2b;} .badge-kik {color: #1f2a44;}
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
