<div align="center">

<img src="assets/brand/logo.png" width="84" alt="Clipper Logo" />

# Clipper

**Studio desktop ringan & cepat untuk memotong video YouTube dan file lokal menjadi klip siap upload (Shorts, Reels, TikTok) — lengkap dengan Studio Editor ala CapCut, AI Viral Finder (Cloud & Lokal), Live Preview, Multi-Rasio Podcast & Gaming, serta AI Auto Caption offline.**

![Rust](https://img.shields.io/badge/Rust-2021-orange?style=flat-square&logo=rust)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?style=flat-square&logo=windows)
![UI](https://img.shields.io/badge/UI-eframe%20%2F%20egui%200.31-A3E635?style=flat-square)
![Media](https://img.shields.io/badge/Engine-yt--dlp%20%2B%20FFmpeg-22D3EE?style=flat-square)
![AI Caption](https://img.shields.io/badge/AI%20Caption-Whisper.cpp-8B5CF6?style=flat-square)
![AI Viral](https://img.shields.io/badge/AI%20Viral-Ollama%20%2F%20BYOK-10B981?style=flat-square)
![Open Source](https://img.shields.io/badge/Open%20Source-Community-22C55E?style=flat-square)

</div>

---

## Kenapa Clipper?

- **Open Source, Ringan & Native** — Kode sumber terbuka dan gratis digunakan, dibangun dengan Rust (`eframe`/`egui`), bukan Electron. Buka cepat, hemat RAM, tanpa watermark, dan tanpa biaya langganan.
- **Unduh & Render Super Cepat** — Mesin unduh paralel HTTP/1.1 ala *Prism* (`MP4 sidx` & `WebM Cues`) melewati pembatasan kecepatan single-stream YouTube, dipadukan dengan dekode & encode GPU adaptif serta render paralel hingga **4 klip/rasio sekaligus**.
- **Alur Lengkap dari Link hingga Siap Posting** — Cari momen paling berpotensi viral lewat *Most Replayed* atau **AI Viral Finder**, render multi-rasio otomatis, lalu poles langsung di **Studio Editor ala CapCut** tanpa pindah aplikasi.
- **100% Kendali Lokal & Privasi** — Pemotongan, rendering, auto caption `whisper.cpp`, hingga AI Lokal **Ollama** berjalan langsung di komputer Anda, atau hubungkan API key milik Anda sendiri (*BYOK*).

---

## Fitur Unggulan

### 1. Studio Editor Video Post-Render (Layout ala CapCut Desktop)
Setelah klip selesai dirender (atau langsung dari video lokal/hasil), Anda dapat mengedit ulang hasilnya tanpa perlu mengulang unduhan dari awal:
- **Tata Letak Desktop 3-Kolom + Timeline Multi-Track**:
  - **Library Kiri**: `Template` subtitle, `Foto` / stiker overlay, dan daftar segmen `Caption`.
  - **Player Tengah (`9:16` / `16:9` WYSIWYG)**: lihat hasil akhir persis seperti yang akan diekspor, dilengkapi tombol transport simbol vektor profesional, kontrol mute/loop, dan pemilih rasio cepat.
  - **Inspector Kanan**: tab `Teks`, `Gaya`, serta `Klip & Foto`.
  - **Timeline 4-Track**: track **`Foto`**, **`Caption`**, **`Video`** (filmstrip frame), dan **`Audio`** (waveform) dalam satu tampilan dengan playhead interaktif.
- **Pemotongan Video Non-Destruktif (Cut / Split / Delete / Trim)**: potong bagian yang membosankan atau salah ucap langsung di timeline dengan sinkronisasi otomatis ke segmen caption dan overlay foto, lengkap dengan **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`).
- **Ganti Rasio Video (Clipper) Langsung di Editor**: ubah rasio klip kapan saja antara `16:9 Asli`, `9:16 Crop Tengah`, `9:16 Blur BG`, `9:16 Podcast Auto-Kamera`, `9:16 Podcast Split`, dan `9:16 Gaming Webcam` (lengkap dengan opsi sudut webcam / `Auto Wajah (AI)`). Preview dan filmstrip otomatis diperbarui tanpa mengunduh ulang dari YouTube.
- **Impor Foto / Stiker Overlay**: tambahkan gambar eksternal (`PNG`, `JPG`, `JPEG`, `WEBP`) di atas klip, seret langsung posisinya di layar preview, serta atur ukuran, opasitas, dan durasi tampilnya. *(Catatan: Editor dirancang khusus untuk mengolah klip/proyek Clipper plus overlay foto, bukan impor video eksternal bebas.)*
- **Edit Caption & Re-Generate Whisper AI di Editor**:
  - Klik segmen caption mana pun untuk langsung melompat ke detik tersebut.
  - Edit teks per segmen, tambah/pisah/gabung segmen, atau jalankan ulang **Auto Caption Whisper AI** yang otomatis mengikuti potongan cut timeline serta dilengkapi filter anti-halusinasi.
- **Autosave & Ekspor Ulang**: seluruh perubahan otomatis tersimpan sebagai proyek sambil Anda bekerja, dan siap diekspor ulang menjadi file MP4 baru (plus salinan otomatis ke Folder Export bila diaktifkan).

### 2. Kustomisasi Subtitle Penuh (8 Template, 4 Preset, 4 Mode, 16 Bahasa)
- **8 Template Siap Pakai 1-Klik di Editor**: `TikTok Viral`, `Hormozi Pop`, `Classic Karaoke`, `Word Pop`, `Neon Gaming`, `Minimalist`, `Cinematic Gold`, dan `Berita Cepat`.
- **4 Preset Bawaan Cepat**: **`TikTok Viral`**, **`Classic Karaoke`**, **`Minimalist`**, dan **`Word Pop`**.
- **4 Mode Kemunculan**: **`Per Kata`**, **`Karaoke Frasa`**, **`Kumulatif`**, dan **`Statis Kalimat`**.
- **16 Bahasa + Deteksi Otomatis**: `Deteksi Otomatis`, `Indonesia`, `Inggris`, `Malaysia`, `Jepang`, `Korea`, `Mandarin`, `Thailand`, `Vietnam`, `Filipino`, `Spanyol`, `Portugis`, `Prancis`, `Jerman`, `Hindi`, `Arab` (serta mode campuran `ID / EN`).
- **Kustomisasi Detail & Interaktif**: atur font, ukuran teks, huruf kapital/tebal, warna teks, warna highlight kata aktif, warna & tebal outline, bayangan, serta lebar kotak teks. **Seret subtitle langsung di layar preview** untuk mengubah posisi secara bebas, dan geser **timing offset** (`-3.0 dtk` hingga `+3.0 dtk`) bila subtitle terasa telat atau terlalu cepat.
- **Subtitle Bawaan YouTube**: juga mendukung unduh `.srt` terpisah maupun **Tempel Klasik (Burn-In)** dari track subtitle YouTube.

### 3. AI Viral Finder (Transkrip → Momen Potensi Trending)
Selain grafik *Most Replayed*, Clipper dapat menganalisis transkrip video YouTube secara otomatis untuk menemukan momen-momen terbaik yang berpotensi viral (lengkap dengan judul, ringkasan alasan, dan rentang waktu) lalu menambahkannya ke daftar Part dalam 1 klik:
- **Cloud BYOK (*Bring Your Own Key*)**: mendukung **`Gemini`** (pencarian model terbaru & termurah otomatis dari API), **`OpenRouter`**, **`Groq`**, **`OpenAI`**, **`DeepSeek`**, serta **`Custom API`** OpenAI-compatible (LM Studio, vLLM, dll.).
- **AI Lokal 100% Offline & Gratis (Ollama)**: cukup 1 klik di menu **Setelan** — Clipper otomatis **mendeteksi kapasitas RAM dan VRAM GPU PC Anda** (mulai kelas pemula/RAM 16 GB hingga VGA *High-End* 16–24 GB+ seperti RTX 2080 / 3080 / 4080 / 4090 / 5090), memasang runtime Ollama, dan memilih/mengunduh model terbaik yang pas (`qwen2.5` / `gemma3`) tanpa perlu API key.

### 4. Live Preview Player, *Most Replayed* & Auto-Posisi
- **Putar langsung rentang clip (`Mulai → Selesai`)** dengan video & audio sinkron di dalam panel preview — mendukung link **YouTube** maupun **File Lokal**.
- Dilengkapi **seek bar interaktif**, tombol **`Play / Jeda`** (`Spasi`), **`Stop`**, **`Mute`**, **`Loop`**, layar **`Perbesar`** (`-5d` / `+5d`), serta garis **playhead putih** yang bergerak di timeline.
- **Storyboard Scrubbing**: geser handle `Mulai` / `Selesai` atau tekan `-5d` / `+5d` untuk mengintip frame detik tersebut secara instan sebelum mengunduh.
- **Rekomendasi *Most Replayed* & Auto-Posisi**: membaca kurva heatmap YouTube dengan pin puncak **`#1`–`#5`**, otomatis menempatkan **Part 1** di puncak `#1`, serta strip rekomendasi cepat (`30d` / `60d` / `90d`, tombol **`▶`**, **`+`**, dan **`Pakai Semua`**).

### 5. Export Multi-Rasio Sekaligus + Preview Live
Pilih satu atau centang beberapa rasio sekaligus untuk dirender dalam satu kali proses unduh, lengkap dengan jendela **Preview & Atur Rasio**:

| Mode Rasio | Fungsi & Keterangan |
| :--- | :--- |
| **`16:9 Asli`** | Mempertahankan format lanskap asli tanpa crop. |
| **`9:16 Crop Tengah`** | Memotong bagian tengah video menjadi vertikal `1080×1920`. |
| **`9:16 Blur BG`** | Video utuh `16:9` di tengah dengan latar belakang blur vertikal ringan. |
| **`9:16 Podcast Auto-Kamera`** | Otomatis mendeteksi posisi pembicara (Tengah / Kiri / Kanan) dan menggeser fokus kamera secara dinamis. |
| **`9:16 Podcast Split`** | Menampilkan dua pembicara sekaligus dalam tata letak atas–bawah (Kiri di atas, Kanan di bawah). |
| **`9:16 Gaming Webcam`** | Layout atas–bawah (**Webcam** di atas `1080×640`, **Gameplay** di bawah `1080×1280`) dengan deteksi wajah AI lintas-frame plus opsi **Pin Titik Webcam Manual** langsung di layar preview. |

### 6. Mesin Unduh Cepat (*Prism-Style*), Export & Performa Lintas GPU
- **Prism Fast Clip (`MP4 sidx` & `WebM Cues`)**: membaca indeks segmen langsung di awal stream lalu mengunduh hanya rentang byte klip via koneksi **HTTP/1.1 IPv4 paralel** terpisah (4 worker video + 2 worker audio pada `googlevideo.com`, chunk adaptif `4 MiB`), sekaligus mendukung unduh **Full Video** multi-koneksi dengan mux `-c copy`.
- **Seleksi Format Progresif HTTPS & Cache 1× per Video**: memilih stream HTTP(S) langsung dari metadata `yt-dlp` (ramah hardware decode `H.264 → VP9 → AV1` + audio `AAC/M4A`) dan meng-*cache* metadata stream 1× per video untuk seluruh daftar Part.
- **Hardware Encoder Otomatis**: mendeteksi dan memakai encoder tercepat yang tersedia (**NVIDIA NVENC**, **AMD AMF**, **Intel QuickSync**, **Apple VideoToolbox**, atau **CPU `libx264`** sebagai cadangan) + dekode GPU (`d3d11va`) dengan fallback otomatis dan `-movflags +faststart`.
- **Render Paralel Adaptif**: mengeksekusi hingga **4 klip/rasio secara bersamaan** menyesuaikan sisa RAM dan kemampuan GPU.
- **Folder Export Sendiri**: atur folder tujuan khusus di Setelan agar setiap klip jadi (termasuk `.srt` bila ada) otomatis disalin ke folder tersebut.
- **Stabilitas FFmpeg & Whisper**: deteksi otomatis isu FFmpeg 8.1 saat pemotongan section (dengan opsi 1-klik FFmpeg 8.0.1 Stabil), watchdog anti-macet, dan alokasi thread Whisper sesuai jumlah core CPU.

### 7. Proyek, Penyimpanan, Update Dalam Aplikasi, Antrean & Tab FAQ
- **Tab Proyek**: semua sesi otomatis tersimpan dan terpisah rapi antara **`Draft`** dan **`Selesai Dirender`**, bisa dibuka kembali di **Home** atau langsung di **Editor**.
- **Update dari Dalam Aplikasi**: cek rilis GitHub terbaru, unduh binary update, dan pasang langsung dari menu **Setelan** tanpa harus membuka browser manual.
- **Manajemen Penyimpanan**: lihat rincian pemakaian disk (cache unduhan, media editor, binary & model AI, folder output) dan bersihkan cache kapan saja.
- **Tab FAQ**: panduan lengkap spesifikasi PC yang direkomendasikan, pilihan model AI (Cloud vs Ollama Lokal) untuk hasil terbaik, serta jawaban cepat kendala umum.
- **Antrean Playlist, Video Lokal & Cookies**: tempel banyak URL sekaligus atau link **Playlist YouTube**, seret (*Drag & Drop*) file video/audio lokal (`MP4`, `MKV`, `MOV`, `WEBM`, `AVI`, `MP3`, `M4A`), aktifkan **Cookies Browser** (`Chrome`, `Edge`, `Firefox`, `Brave`, `Opera`), dan kelola file di **Tab Hasil**.

---

## Shortcut Keyboard (Editor & Preview)

| Shortcut | Fungsi |
| :--- | :--- |
| **`Spasi`** | Play / Jeda video preview & Editor |
| **`Ctrl+B`** atau **`S`** | Split / Potong klip video tepat di posisi playhead (Editor) |
| **`Del`** atau **`Backspace`** | Hapus klip video, segmen caption, atau overlay foto yang terpilih (Editor) |
| **`Ctrl+Z`** | Undo perubahan terakhir di Editor |
| **`Ctrl+Y`** / **`Ctrl+Shift+Z`** | Redo perubahan di Editor |

---

## Cara Pakai Singkat

1. **Tempel Link atau Seret File** — Klik **Tempel** untuk link YouTube/Playlist lalu tekan **Cek Video**, atau klik **Lokal** / seret file video langsung ke aplikasi.
2. **Pilih Momen Terbaik** — Pakai pin **`#1`–`#5` Most Replayed**, klik **Cari Momen Viral (AI)** dari transkrip, bagi otomatis per durasi, atau atur rentang manual lalu tekan **`Spasi`** untuk live preview.
3. **Atur Rasio & Subtitle** — Pilih `16:9` / `9:16` / `Podcast` / `Gaming Webcam` (bisa centang multi-rasio sekaligus) dan aktifkan **AI Caption (CapCut)** bila ingin subtitle otomatis.
4. **Download atau Antrekan** — Klik **Download Part** (atau **+ Antrean** untuk batch banyak video).
5. **Poles di Studio Editor** — Buka hasil klip di tab **Editor** (dari **Hasil** atau **Proyek**) untuk memotong bagian video, mengganti rasio klip, menambah stiker/foto overlay, menyunting teks/gaya subtitle ala CapCut, lalu klik **Render & Ekspor Klip**.

---

## Alat Pendukung (Instalasi 1-Klik di Aplikasi)

Clipper otomatis mendeteksi alat di sistem (`PATH`) dan menyediakan pemasangan maupun pembaruan **1-klik** di menu **Setelan**:

| Alat | Fungsi | Pemasangan |
| :--- | :--- | :--- |
| **`yt-dlp`** | Mengambil metadata, heatmap *Most Replayed*, transkrip/subtitle, dan stream YouTube | Otomatis 1-klik di **Setelan** |
| **`ffmpeg`** | Pemrosesan video/audio, live preview, filmstrip, render multi-rasio & GPU encoding | Otomatis 1-klik di **Setelan** |
| **`deno`** | Runtime JavaScript untuk ekstraksi YouTube modern (*EJS*) | Otomatis 1-klik di **Setelan** |
| **`whisper.cpp`** | Mesin **AI Auto Caption** offline (`whisper-cli` + model `Large-v3-Turbo` / `Small` / `Base`) | Otomatis 1-klik di **Setelan** |
| **`Ollama`** *(Opsional)* | Mesin **AI Viral Finder** lokal offline (otomatis memilih model sesuai RAM & VRAM PC) | Otomatis 1-klik di **Setelan → AI Viral Finder** |

---

## Instalasi & Build dari Source (Windows)

### Unduh Rilis Siap Pakai (Direkomendasikan)
Unduh langsung `clipper.exe` versi terbaru dari halaman **GitHub Releases** repository ini, jalankan tanpa perlu instalasi rumit, atau perbarui langsung lewat tombol **Cek Update** di menu **Setelan**.

### Build dari Source

#### Prasyarat Build
- [Rust Toolchain](https://rustup.rs/) (`cargo` & `rustc`, edisi 2021)
- **Visual Studio Build Tools (C++ / MSVC)** untuk linking native Windows (`rc.exe`, `winmm.lib`, `kernel32.lib`)

#### Perintah

```powershell
# Jalankan dalam mode development
cargo run

# Jalankan seluruh unit test
cargo test

# Build binary release (.exe tanpa jendela console)
cargo build --release
```

File executable hasil build release akan tersimpan di:

```text
target\release\clipper.exe
```

---

## Struktur Proyek

```text
Clipper/
├── assets/
│   ├── brand/            # Logo & ikon aplikasi (.png / .ico)
│   ├── icons/            # Ikon navigasi, aksi, dan alat pendukung
│   └── illustrations/    # Ilustrasi empty state & preview backdrop
├── src/
│   ├── main.rs           # Entry point & konfigurasi window eframe
│   ├── config.rs         # Konfigurasi persisten, preset kualitas, rasio, subtitle & AI
│   ├── ai_viral.rs       # AI Viral Finder (Gemini auto-model, OpenRouter, Groq, OpenAI, DeepSeek, Ollama)
│   ├── local_ai.rs       # Deteksi RAM/VRAM PC, installer 1-klik Ollama & auto-pilih model
│   ├── fast_dl.rs        # Mesin unduh paralel HTTP/1.1 & parser indeks segmen MP4 sidx / WebM Cues
│   ├── ytdlp.rs          # Integrasi yt-dlp, seleksi format HTTPS, heatmap, storyboard & preview
│   ├── local_video.rs    # Probe & pemrosesan file video/audio lokal via FFmpeg & render batch GPU
│   ├── preview_player.rs # Live preview player (FFmpeg pipe + Windows winmm audio)
│   ├── podcast.rs        # Deteksi layout pembicara & auto-switching kamera podcast
│   ├── gaming.rs         # Deteksi webcam temporal lintas-frame untuk gameplay 9:16
│   ├── captions.rs       # Subtitle YouTube, AI Auto Caption Whisper & generator gaya .ass / .srt
│   ├── editor.rs         # Filmstrip, waveform, probe dimensi & pipeline render ulang Editor
│   ├── projects.rs       # Penyimpanan sesi/proyek (Draft & Selesai Dirender), model cut & overlay
│   ├── storage.rs        # Pemindai pemakaian disk & pembersih cache unduhan/media editor
│   ├── updater.rs        # Cek & pasang pembaruan langsung dari GitHub Releases
│   ├── tools.rs          # Deteksi, installer 1-klik, & pemilihan GPU encoder paralel adaptif
│   ├── time_utils.rs     # Parsing timestamp, estimasi render & parser progres
│   └── ui/
│       ├── mod.rs        # Palet tema Obsidian + Electric Lime & komponen UI/ikon vektor bersama
│       ├── app.rs        # Logika UI utama (Home, Antrean, Hasil, Proyek, FAQ, Log, Setelan)
│       ├── editor_view.rs # Antarmuka Studio Editor 3-kolom & timeline 4-track ala CapCut
│       ├── assets.rs     # Pemuatan aset PNG tertanam
│       └── timeline.rs   # Timeline interaktif, kurva heatmap, pin puncak & playhead
├── build.rs              # Embed ikon Windows ke clipper.exe
├── Cargo.toml
└── Cargo.lock
```

---

## Tips Pemakaian

- **Akurasi AI Auto Caption Bahasa Indonesia Terbaik**: Pastikan model Whisper menggunakan preset **`Large-v3-Turbo`** di **Setelan** (atau saat instalasi lewat menu **Sub**).
- **Rekomendasi AI Viral Finder Terbaik**: Cek tab **FAQ** di dalam aplikasi untuk panduan pemilihan provider Cloud gratis/murah (seperti Gemini / Groq / OpenRouter) maupun model **Ollama** lokal yang paling pas untuk RAM/VRAM PC Anda.
- **Video Gaming dengan Posisi Facecam Unik**: Di **Preview & Atur Rasio** atau di panel **`Klip & Foto`** Editor, pilih `9:16 Gaming Webcam` lalu pilih sudut webcam atau klik/geser langsung kotak kamera di layar preview untuk mengunci titik wajah streamer.
- **Error Verifikasi Bot / Video Member YouTube**: Di menu **Setelan**, aktifkan **Cookies Browser** sesuai browser yang sudah login ke YouTube (mis. Chrome atau Edge).

---

## Open Source & Kontribusi

**Clipper** dibagikan sebagai proyek **Open Source** agar komunitas dan kreator bebas menggunakan aplikasi ini, mempelajari kode sumbernya, melaporkan bug, memberi masukan fitur, maupun ikut mengembangkannya bersama.

### Cara Berkontribusi

1. **Fork** repository ini ke akun GitHub Anda.
2. Buat branch baru untuk perubahan Anda (misalnya `feat/nama-fitur` atau `fix/nama-bug`).
3. Lakukan perubahan dan pastikan seluruh unit test lolos dengan menjalankan:
   ```powershell
   cargo test
   ```
4. Buat **Pull Request** ke branch `main` dengan penjelasan singkat mengenai perubahan yang dibuat.

### Mendukung Proyek
- Menemukan bug atau punya ide fitur baru? Silakan buka **GitHub Issues**.
- Merasa aplikasi ini terbantu untuk workflow konten Anda? Jangan lupa berikan **Star ⭐** di repository ini agar lebih banyak kreator lain menemukannya!

---

## Catatan Penggunaan

Clipper ditujukan untuk keperluan pengarsipan pribadi, riset, dan pembuatan klip transformatif yang mematuhi ketentuan hak cipta serta kebijakan platform sumber video.
