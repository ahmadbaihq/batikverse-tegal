# BATIKVERSE — Digitalisasi, Analitik Warisan Budaya & Asisten AI Batik Tegalan

**Subtema:** Pariwisata dan Budaya *(AI & Coding Dashboard Challenge — Festival & Expo Sains Data Nasional 2026)*  
**Live Demo:** https://ahmadbaihq-batikverse-tegal-app-vi71av.streamlit.app/  
**Alur Utama:** `Data Terverifikasi → Informasi Budaya → Insight Kesenjangan → Solusi Pelestarian`

## Fitur Utama
1. **Cultural Analytics Dashboard:** KPI dinamis, 4 visualisasi interaktif Plotly, filter multi-dimensi, penghitungan **Indeks Kelengkapan Dokumentasi Budaya (IKDB)**, serta panel **Insight & Rekomendasi Berbasis Data**.
2. **Digital Heritage Catalog & QR Generator:** Katalog dwibahasa (Indonesia/Inggris) untuk 25 motif Batik Tegalan beserta QR Code per motif (`?motif=BT-XX`) yang dapat diunduh sebagai PNG.
3. **AI Cultural & Insight Assistant (Grounded):** Pencarian berbasis TF-IDF (*scikit-learn*) yang hanya menjawab dari basis data terverifikasi dan jujur menyatakan `"Belum Terdokumentasi"` apabila informasi belum tersedia.
4. **Transparansi Sumber & Privasi:** Seluruh entri pengrajin dianonimkan ke tingkat sentra tanpa data pribadi sensitif.

## Dokumentasi Audit & Kesiapan Lomba (`docs/`)
* [Audit Validitas 25 Motif (1-per-1)](docs/AUDIT_VALIDITAS_25_MOTIF.md) — verifikasi sumber primer (*Wicara* Undip 2025, *Publicomm* UPS Tegal 2025, KIK DJKI) dan pemisahan fakta vs interpretasi.
* [Panduan Tanya Jawab Juri (Q&A Defense)](docs/PERSIAPAN_TANYA_JAWAB_JURI.md) — penjelasan metrik **IKDB 69,6%**, keterbatasan pembobotan, dan integritas data.
* [Skrip Demo 3 Menit](SKRIP_DEMO_3_MENIT.md) — naskah demonstrasi video & final.

## Cara Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Deploy Gratis ke Streamlit Community Cloud (Link Terbuka Tanpa Izin Khusus)
1. Unggah seluruh isi folder `batikverse_app/` ke repositori GitHub publik.
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repositori tersebut, atur **Main file path** = `app.py`, lalu klik **Deploy**.
3. Salin tautan aplikasi yang aktif ke file `DASHBOARD_NamaTim_NamaKampus.pdf` dan Google Form pengumpulan.
