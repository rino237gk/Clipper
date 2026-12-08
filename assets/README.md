# Panduan Penempatan Aset Clipper

Letakkan seluruh file desain Anda ke dalam folder sesuai kategori berikut agar siap ditanamkan ke dalam aplikasi Rust (`clipper.exe`):

```text
assets/
├── brand/
│   ├── icon.ico            # Ikon executable Windows (16..256 px)
│   ├── icon.png            # Ikon jendela / taskbar (256x256 px)
│   └── logo.png            # Logo sidebar kiri atas (128x128 px, opsional jika sama dengan icon.png)
├── icons/
│   ├── nav/                # 5 ikon sidebar (48x48 px PNG transparan, warna putih #FFFFFF)
│   │   ├── nav_home.png
│   │   ├── nav_results.png
│   │   ├── nav_logs.png
│   │   ├── nav_help.png
│   │   └── nav_settings.png
│   ├── actions/            # 12 ikon aksi & kontrol UI (32x32 / 48x48 px PNG transparan, putih #FFFFFF)
│   │   ├── ic_paste.png
│   │   ├── ic_link.png
│   │   ├── ic_scissors.png
│   │   ├── ic_video.png
│   │   ├── ic_hd.png
│   │   ├── ic_precision.png
│   │   ├── ic_folder.png
│   │   ├── ic_split.png
│   │   ├── ic_chapters.png
│   │   ├── ic_download.png
│   │   ├── ic_play.png
│   │   └── ic_trash.png
│   └── tools/              # 3 badge mini alat di modal Pengaturan (48x48 px PNG transparan)
│       ├── tool_ytdlp.png
│       ├── tool_ffmpeg.png
│       └── tool_deno.png
├── illustrations/          # Ilustrasi empty state & placeholder (PNG transparan)
│   ├── empty_clips.png     # 320x180 px
│   ├── empty_results.png   # 240x160 px
│   └── preview_bg.png      # 568x316 px (16:9)
└── fonts/                  # (Opsional) Font .ttf untuk UI & timestamp
    ├── PlusJakartaSans-Regular.ttf
    ├── PlusJakartaSans-Bold.ttf
    └── JetBrainsMono-Regular.ttf
```

> Setelah semua file ditaruh di folder masing-masing, beri tahu saya agar langsung dipasang ke UI dan ikon `.exe` Clipper.
