# Panduan Tanya Jawab Juri (Q&A Defense) — BATIKVERSE

**Prinsip Utama saat Menjawab Juri:**  
> *"BATIKVERSE tidak dirancang untuk terlihat punya banyak data atau serba tahu, melainkan untuk membedakan secara tegas mana **fakta terverifikasi**, mana **interpretasi tanpa sumber yang kami buang**, dan mana **yang belum diketahui**."*

---

### 1. "Mengapa jumlah dataset hanya 25 motif? Apakah itu cukup?"
* **Jawaban Inti:** Fokus BATIKVERSE adalah **kualitas verifikasi dan keterlacakan sumber (bobot 15% Kualitas Data & 20% Analisis)**, bukan kuantitas massal yang tidak bisa dipertanggungjawabkan.
* **Bukti Nyata:** 20 dari 25 motif berasal langsung dari sumber primer & resmi yang dapat ditelusuri sampai halaman/DOI-nya: 14 motif hasil wawancara pengrajin Desa Bengle (*Wicara* Undip, 2025, hal. 33–42), 3 motif studi Kota Tegal (*Publicomm*, 2025, hal. 22–30), 2 motif tercatat resmi di Pangkalan Data KIK DJKI, serta 1 teknik resmi Pemkot Tegal/RRI (*Batik Ciprat*). Sisanya (5 motif klasik) sengaja dimasukkan sebagai kelompok uji untuk memotret kesenjangan dokumentasi secara jujur.

### 2. "Kenapa ada 5 motif yang filosofi dan sejarahnya masih 'Belum Terdokumentasi'? Bukannya kurang lengkap?"
* **Jawaban Inti:** Justru **kekosongan itu adalah temuan dan kontribusi penelitian kami**. Jika kami memaksakan 100% terisi dengan mengarang atau mengambil filosofi umum (misalnya memakai makna umum Kawung keraton untuk *Kawung Melinjo*, atau makna umum bunga cempaka untuk *Cempaka Mulya*), maka itu melanggar etika data dan integritas budaya.
* **Bukti Audit & Angka Final:** Melalui audit 1-per-1 (`AUDIT_VALIDITAS_25_MOTIF.md`), 5 motif klasik (*Blarak Saleret, Semut Runtung, Cempaka Mulya, Kawung Melinjo, Gibrikan*) diturunkan ke status `Belum Terdokumentasi` (IKDB **20,0%**) karena belum ada wawancara primer maupun catatan KIK yang mendukung filosofi dan sejarahnya. Akibat penerapan kriteria ketat ini, rata-rata IKDB keseluruhan tercatat sebesar **69,6%** (`(2×100 + 18×80 + 5×20) / 25`, dengan 80,0% filosofi terverifikasi, 80,0% sejarah terverifikasi, dan 8,0% tercatat KIK DJKI), serta mengungkap **Paradoks Motif Klasik**: kategori *Klasik* memiliki rata-rata IKDB terendah (**52,0%**) dibanding *Kontemporer* (**80,0%**) dan *Pengembangan Pesisiran* (**82,2%**).

### 3. "Bagaimana Anda memastikan filosofi yang tercantum bukan hasil karangan AI?"
* **Jawaban Inti:** Ada dua lapis pengamanan:
  1. **Kurasi Sumber Ketat:** Seluruh filosofi 20 motif terverifikasi merujuk verbatim pada PDF jurnal ber-DOI (*Wicara* Undip & *Publicomm*), Pangkalan Data KIK DJKI, atau portal Pemkot Tegal.
  2. **Arsitektur AI *Grounded Retrieval*:** Asisten AI di BATIKVERSE tidak memakai *free-generation* yang rawan halusinasi, melainkan *TF-IDF cosine similarity* (`scikit-learn`) yang hanya mengambil isi terverifikasi dari CSV. Ketika ditanya motif seperti *Gibrikan*, asisten secara eksplisit menyatakan *Belum Terdokumentasi* dan menolak mengarang.

### 4. "Mengapa formula IKDB memberi bobot setara (20% per indikator)? Apakah filosofi tidak lebih penting?"
* **Jawaban Inti:** IKDB dirancang sebagai **indeks operasional komparatif** dengan 5 indikator biner ($I_1 \dots I_5 \in \{0,1\}$) berbobot setara **20%** agar transparan, tidak subjektif, dan mudah diaudit ulang oleh siapa pun langsung dari CSV.
* **Keterbatasan yang Kami Akui:** Kami mencantumkan secara eksplisit di Tab 4 bahwa IKDB bukan standar baku Kemendikbud/UNESCO; pada tahap lanjutan bersama Dinas Kebudayaan atau pakar kriya, skema pembobotan dapat disesuaikan (mis. memakai *Analytical Hierarchy Process* / bobot pakar agar filosofi dan KIK DJKI berbobot lebih tinggi).

### 5. "Mengapa tidak ada data transaksi penjualan atau jumlah scan QR pengunjung?"
* **Jawaban Inti:** Mengikuti aturan guidebook untuk tidak merekayasa data maupun memakai data survei/penggunaan fiktif, kami tidak menyertakan angka kunjungan QR buatan karena platform BATIKVERSE baru diluncurkan pada kompetisi ini. Modul QR Code sudah aktif di Tab 2 agar setelah diadopsi oleh ~150+ IKM binaan Tegal, data interaksi pengunjung nyata dapat terekam secara bertahap.

### 6. "Kenapa data nama pengrajin dan nomor HP tidak ditampilkan di dataset?"
* **Jawaban Inti:** Sesuai ketentuan privasi data pada Guidebook halaman 10 poin 3 (*data pribadi seperti nama, nomor telepon, dan alamat wajib dianonimkan*), kami mengagregasi lokasi ke tingkat sentra (`Sentra Bengle`, `Sentra Kota Tegal`, `Sentra Kab. Tegal`) tanpa mempublikasikan identitas pribadi pengrajin.
