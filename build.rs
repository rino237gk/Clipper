use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/brand/icon.ico");
    println!("cargo:rerun-if-changed=assets/brand/icon.png");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let src_ico = PathBuf::from("assets/brand/icon.ico");
    let raw = match fs::read(&src_ico) {
        Ok(b) => b,
        Err(e) => {
            println!("cargo:warning=Tidak bisa membaca assets/brand/icon.ico: {e}");
            return;
        }
    };

    let ico_path = out_dir.join("clipper.ico");
    if raw.len() >= 4 && raw[..4] == [0x00, 0x00, 0x01, 0x00] {
        if let Err(e) = fs::write(&ico_path, &raw) {
            println!("cargo:warning=Gagal menulis clipper.ico: {e}");
            return;
        }
    } else if raw.len() >= 24 && raw[..4] == [0x89, b'P', b'N', b'G'] {
        // Wrap PNG-formatted icon bytes inside a standard 22-byte Windows ICO container.
        let width = u32::from_be_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let height = u32::from_be_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let w_byte: u8 = if width >= 256 { 0 } else { width as u8 };
        let h_byte: u8 = if height >= 256 { 0 } else { height as u8 };
        let bytes_in_res = (raw.len() as u32).to_le_bytes();
        let offset = 22_u32.to_le_bytes();

        let mut ico_buf = Vec::with_capacity(22 + raw.len());
        // ICONDIR (6 bytes)
        ico_buf.extend_from_slice(&[0x00, 0x00, 0x01, 0x00, 0x01, 0x00]);
        // ICONDIRENTRY (16 bytes)
        ico_buf.push(w_byte);
        ico_buf.push(h_byte);
        ico_buf.push(0); // color palette count
        ico_buf.push(0); // reserved
        ico_buf.extend_from_slice(&1_u16.to_le_bytes()); // color planes
        ico_buf.extend_from_slice(&32_u16.to_le_bytes()); // bits per pixel
        ico_buf.extend_from_slice(&bytes_in_res);
        ico_buf.extend_from_slice(&offset);
        ico_buf.extend_from_slice(&raw);

        if let Err(e) = fs::write(&ico_path, &ico_buf) {
            println!("cargo:warning=Gagal menulis clipper.ico hasil konversi: {e}");
            return;
        }
    } else {
        println!("cargo:warning=Format assets/brand/icon.ico tidak dikenali.");
        return;
    }

    let rc_path = out_dir.join("clipper.rc");
    let res_path = out_dir.join("clipper.res");
    if let Err(e) = fs::write(&rc_path, "1 ICON \"clipper.ico\"\n") {
        println!("cargo:warning=Gagal menulis clipper.rc: {e}");
        return;
    }

    match Command::new("rc.exe")
        .current_dir(&out_dir)
        .args(["/nologo", "/fo", "clipper.res", "clipper.rc"])
        .status()
    {
        Ok(status) if status.success() && res_path.exists() => {
            println!("cargo:rustc-link-arg-bins={}", res_path.display());
        }
        Ok(status) => {
            println!("cargo:warning=rc.exe gagal dengan status {status}");
        }
        Err(e) => {
            println!("cargo:warning=rc.exe tidak ditemukan ({e}); ikon .exe dilewati.");
        }
    }
}
