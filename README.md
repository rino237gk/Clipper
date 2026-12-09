<div align="center">

<img src="assets/brand/logo.png" width="84" alt="Clipper Logo" />

# Clipper

**Studio desktop ringan untuk memotong video YouTube & file lokal menjadi klip siap upload (Shorts, Reels, TikTok) — lengkap dengan Live Preview, deteksi momen Most Replayed, Auto-Kamera Podcast & Gaming, serta AI Auto Caption gaya CapCut.**

![Rust](https://img.shields.io/badge/Rust-2021-orange?style=flat-square&logo=rust)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?style=flat-square&logo=windows)
![UI](https://img.shields.io/badge/UI-eframe%20%2F%20egui%200.31-A3E635?style=flat-square)
![Media](https://img.shields.io/badge/Engine-yt--dlp%20%2B%20FFmpeg-22D3EE?style=flat-square)
![AI Caption](https://img.shields.io/badge/AI%20Caption-Whisper.cpp-8B5CF6?style=flat-square)

</div>

---

## Kenapa Clipper?

- **Ringan & Native** — Dibangun dengan Rust (`eframe`/`egui`), bukan Electron. Buka cepat, hemat RAM, tanpa watermark, dan tanpa biaya langganan.
- **Unduh & Render Super Cepat** — Mesin unduh paralel HTTP/1.1 ala *Prism* (`MP4 sidx` & `WebM Cues`) melewati pembatasan kecepatan single-stream YouTube, dipadukan dengan dekode & encode GPU untuk semua kelas VGA dari low-end hingga RTX 5060.
- **100% Proses Lokal di PC** — Video dipotong, dirender, dan diberi subtitle langsung di komputer Anda dengan akselerasi GPU.
- **Dibuat untuk Kreator Klip & Konten Pendek** — Mulai dari podcast 2 orang, livestream gaming dengan facecam, hingga video panjang ber-chapter semuanya bisa langsung diubah ke rasio `9:16` siap posting.

---

## Fitur Unggulan

### 1. Live Preview Player & Storyboard Scrubbing
- **Putar langsung rentang clip (`Mulai → Selesai`)** dengan video & audio sinkron langsung di dalam panel preview — mendukung link **YouTube** maupun **File Lokal**.
- Dilengkapi **seek bar interaktif**, tombol **`Play / Jeda`** (shortcut **`Spasi`**), **`Stop`**, **`Mute`**, **`Loop`**, layar **`Perbesar`** (`-5d` / `+5d`), serta garis **playhead putih** yang bergerak di timeline.
- **Storyboard Scrubbing**: Geser handle `Mulai` / `Selesai` atau tekan `-5d` / `+5d` untuk mengintip frame detik tersebut secara instan tanpa mengunduh video lebih dulu.

### 2. Rekomendasi *Most Replayed* & Auto-Posisi
- Membaca grafik **Most Replayed (Heatmap)** YouTube langsung di atas timeline lengkap dengan **pin puncak `#1`–`#5`**.
- **Auto-Posisi Otomatis**: Saat link YouTube dimuat, Clipper otomatis menandai dan memposisikan **Part 1** tepat ke momen **`#1`** paling sering diputar ulang (bisa diaktifkan/nonaktifkan dari checkbox `Auto-Posisi`).
- **Strip Rekomendasi Cepat**: Pilih durasi clip (`30d` / `60d` / `90d`), klik chip `#1`–`#5` untuk melompat ke momen, klik **`▶`** untuk langsung memutarnya, klik **`+`** untuk menambahkannya sebagai Part baru, atau **`Pakai Semua`** untuk langsung membuat daftar part sekaligus.

### 3. Export Multi-Rasio Sekaligus + Preview Live
Pilih satu atau centang beberapa rasio sekaligus untuk dirender dalam satu kali proses unduh, lengkap dengan jendela **Preview & Atur Rasio**:

| Mode Rasio | Fungsi & Keterangan |
| :--- | :--- |
| **`16:9 Asli`** | Mempertahankan format lanskap asli tanpa crop. |
| **`9:16 Crop Tengah`** | Memotong bagian tengah video menjadi vertikal `1080×1920`. |
| **`9:16 Blur BG`** | Video utuh `16:9` di tengah dengan latar belakang blur vertikal. |
| **`9:16 Podcast Auto-Kamera`** | Otomatis mendeteksi posisi pembicara (Tengah / Kiri / Kanan) dan menggeser fokus kamera secara dinamis. |
| **`9:16 Podcast Split`** | Menampilkan dua pembicara sekaligus dalam tata letak atas–bawah (Kiri di atas, Kanan di bawah). |
| **`9:16 Gaming + Webcam`** | Layout atas–bawah (**Webcam** di atas `1080×640`, **Gameplay** di bawah `1080×1280`) dengan deteksi wajah temporal lintas-frame plus opsi **Pin Titik Webcam Manual** langsung dengan klik/geser di layar preview. |

### 4. AI Auto Caption Offline (Gaya CapCut) & Subtitle YouTube
- **AI Auto Caption (Gaya CapCut / `whisper.cpp`)**: Pembuatan subtitle otomatis 100% offline dengan sorotan aktif kata per kata (`.ass`). Mendukung preset model **`Large-v3-Turbo`** (~547 MB, akurasi Bahasa Indonesia terbaik), **`Small`**, dan **`Base`**, lengkap dengan pre-filter kejernihan vokal.
- **Subtitle YouTube**: Mendukung pengunduhan subtitle bawaan YouTube (`.srt` terpisah) maupun **burn-in** langsung ke video untuk Bahasa Indonesia (`ID`), Inggris (`EN`), atau kombinasi `ID / EN`.

### 5. Potong Fleksibel, Antrean Playlist & File Lokal (Drag & Drop)
- Tambah banyak Part secara manual (`MM:SS` / `HH:MM:SS`), bagi rata otomatis per durasi (`Bagi Otomatis` tiap 30 dtk – 10 mnt), atau konversi seluruh **Chapter YouTube** menjadi daftar Part dalam 1 klik.
- **Tab Antrean**: Tempel banyak URL video sekaligus atau link **Playlist YouTube** untuk diproses berurutan.
- **Video Lokal (Drag & Drop)**: Seret file video/audio langsung ke jendela aplikasi (`MP4`, `MKV`, `MOV`, `WEBM`, `AVI`, `MP3`, `M4A`) untuk dipotong, diubah rasio, atau diberi auto caption.

### 6. Mesin Unduh Cepat (*Prism-Style*) & Optimasi Render Lintas GPU
- **Prism Fast Clip (`MP4 sidx` & `WebM Cues`)**: Membaca indeks segmen langsung di awal stream lalu mengunduh hanya rentang byte klip via koneksi **HTTP/1.1 IPv4 paralel** terpisah (4 worker video + 2 worker audio pada `googlevideo.com`, chunk adaptif `4 MiB`) untuk melewati throttle single-stream YouTube, sekaligus mendukung unduh **Full Video** multi-koneksi dengan mux `-c copy`.
- **Seleksi Format Progresif HTTPS & Cache 1× per Video**: Memilih stream HTTP(S) langsung dari metadata `yt-dlp` (menghindari stream HLS `m3u8` yang lambat) dengan urutan codec ramah hardware-decode lintas GPU (`H.264 → VP9 → AV1`) + audio `AAC`/`M4A`, serta meng-*cache* URL & indeks segmen **1× per video** untuk seluruh daftar Part.
- **Render GPU/CPU Tanpa Bottleneck (Low-End hingga High-End)**: Mendukung dekode hardware (`-hwaccel d3d11va`) dan preset encoder cepat (**NVIDIA NVENC** `-preset p2`, **AMD AMF** `-quality speed`, **Intel QuickSync** `-preset veryfast`, **CPU `libx264`** `-preset superfast`) dengan fallback otomatis ke CPU, *zero double re-encode*, `-c:a copy` + `-movflags +faststart`, ekspor paralel hingga 2 rasio sekaligus pada NVENC, serta efek `9:16 Blur BG` ringan (`270×480` downscale-blur).
- **Stabilitas FFmpeg & Whisper**: Deteksi otomatis bug **FFmpeg 8.1** saat memotong section (dengan opsi 1-klik **FFmpeg 8.0.1 Stabil**), watchdog anti-macet, dan alokasi thread Whisper otomatis menyesuaikan jumlah core CPU.

### 7. Manajemen Hasil, Cookies & Kontrol Lengkap
- Menampilkan estimasi waktu render sebelum mulai serta **timer countdown live** saat proses berjalan.
- **Cookies Browser** (`Chrome`, `Edge`, `Firefox`, `Brave`, `Opera`), opsi simpan **subfolder per video**, **suara notifikasi**, dan **Tab Hasil** untuk langsung memutar file, membuka folder di Windows Explorer, atau menghapus hasil.

---

## Cara Pakai Singkat

1. **Tempel Link atau Seret File** — Klik **Tempel** untuk link YouTube/Playlist lalu tekan **Cek Video**, atau klik **Lokal** / seret file video langsung ke aplikasi.
2. **Pilih Momen & Preview** — Gunakan momen **#1–#5 Most Replayed** yang otomatis direkomendasikan atau geser handle timeline, lalu klik **`▶ Play`** / tekan **`Spasi`** untuk memutar preview sebelum download.
3. **Atur Rasio & Subtitle** — Pilih `16:9` / `9:16` / `Podcast` / `Gaming + Webcam` (bisa centang lebih dari 1 rasio) dan pilih mode **Sub** bila ingin Auto Caption gaya CapCut.
4. **Download atau Antrekan** — Klik **Download Part** (atau **+ Antrean** untuk batch banyak video). Hasil siap dilihat dan diputar di tab **Hasil**.

---

## Alat Pendukung (Instalasi 1-Klik di Aplikasi)

Clipper otomatis mendeteksi alat di sistem (`PATH`) dan menyediakan pemasangan/pembaruan **1-klik** di menu **Alat (Pengaturan)**:

| Alat | Fungsi | Pemasangan |
| :--- | :--- | :--- |
| **`yt-dlp`** | Mengambil metadata, heatmap *Most Replayed*, subtitle, dan stream YouTube | Otomatis 1-klik di menu **Alat** |
| **`ffmpeg`** | Pemrosesan video, audio, live preview player, render multi-rasio & GPU encoding | Otomatis 1-klik di menu **Alat** |
| **`deno`** | Runtime JavaScript untuk ekstraksi YouTube modern (*EJS*) | Otomatis 1-klik di menu **Alat** |
| **`whisper.cpp`** | Mesin **AI Auto Caption** offline (`whisper-cli` + model `Large-v3-Turbo` / `Small` / `Base`) | Otomatis 1-klik di menu **Alat** / menu **Sub** |

---

## Build dari Source (Windows)

### Prasyarat Build
- [Rust Toolchain](https://rustup.rs/) (`cargo` & `rustc`, edisi 2021)
- **Visual Studio Build Tools (C++ / MSVC)** untuk linking native Windows (`rc.exe`, `winmm.lib`)

### Perintah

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
│   ├── brand/          # Logo & ikon aplikasi (.png / .ico)
│   ├── icons/          # Ikon navigasi, aksi, dan alat pendukung
│   └── illustrations/  # Ilustrasi empty state & preview backdrop
├── src/
│   ├── main.rs         # Entry point & konfigurasi window eframe
│   ├── config.rs       # Konfigurasi persisten, preset kualitas, rasio & Whisper
│   ├── fast_dl.rs      # Mesin unduh paralel HTTP/1.1 & parser indeks segmen MP4 sidx / WebM Cues
│   ├── ytdlp.rs        # Integrasi yt-dlp, seleksi format HTTPS, heatmap, storyboard & preview
│   ├── local_video.rs  # Probe & pemrosesan file video/audio lokal via FFmpeg & render batch GPU
│   ├── preview_player.rs # Live preview player (FFmpeg pipe + Windows winmm audio)
│   ├── podcast.rs      # Deteksi layout pembicara & auto-switching kamera podcast
│   ├── gaming.rs       # Deteksi webcam temporal lintas-frame untuk gameplay 9:16
│   ├── captions.rs     # Subtitle YouTube & AI Auto Caption gaya CapCut (.ass / .srt)
│   ├── tools.rs        # Deteksi, installer 1-klik, & pemilihan GPU encoder
│   ├── time_utils.rs   # Parsing timestamp, estimasi render & parser progres
│   └── ui/
│       ├── mod.rs      # Palet tema Obsidian + Electric Lime & komponen UI bersama
│       ├── app.rs      # Logika UI utama (Home, Antrean, Hasil, Log, Modal)
│       ├── assets.rs   # Pemuatan aset PNG tertanam
│       └── timeline.rs # Timeline interaktif, kurva heatmap, pin puncak & playhead
├── build.rs            # Embed ikon Windows ke clipper.exe
├── Cargo.toml
└── Cargo.lock
```

---

## Tips Pemakaian

- **Akurasi AI Auto Caption Bahasa Indonesia Terbaik**: Buka **Alat → Pengaturan Alat** (atau lewat menu **Sub**) dan pastikan model menggunakan preset **`Large-v3-Turbo`**.
- **Video Gaming dengan Posisi Facecam Unik**: Di dropdown **Rasio → Preview & Atur Rasio**, pilih `9:16 Gaming + Webcam` lalu klik/geser langsung kotak kamera di layar preview untuk mengunci titik wajah streamer secara manual.
- **Error Verifikasi Bot / Video Member YouTube**: Di menu **Alat**, aktifkan **Cookies Browser** sesuai browser yang sudah login ke YouTube (mis. Chrome atau Edge).

---

## Catatan Penggunaan

Clipper ditujukan untuk keperluan pengarsipan pribadi, riset, dan pembuatan klip transformatif yang mematuhi ketentuan hak cipta serta kebijakan platform sumber video.
