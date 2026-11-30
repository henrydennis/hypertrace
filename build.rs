use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/macos_camera.m");
    println!("cargo:rerun-if-changed=src/ui.html");
    println!("cargo:rerun-if-changed=src/obs.html");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
        let obj_path = out_dir.join("macos_camera.o");
        let lib_path = out_dir.join("libmacos_camera.a");

        let status = Command::new("clang")
            .args([
                "-c",
                "-O3",
                "-fobjc-arc",
                "-fmodules",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "src/macos_camera.m",
                "-o",
            ])
            .arg(&obj_path)
            .status()
            .expect("failed to invoke clang for macos_camera.m");
        assert!(status.success(), "clang failed to compile src/macos_camera.m");

        let status = Command::new("ar")
            .args(["rcs"])
            .arg(&lib_path)
            .arg(&obj_path)
            .status()
            .expect("failed to invoke ar");
        assert!(status.success(), "ar failed to archive libmacos_camera.a");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=macos_camera");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=ImageIO");
        println!("cargo:rustc-link-lib=framework=CoreGraphics");
    }
}
