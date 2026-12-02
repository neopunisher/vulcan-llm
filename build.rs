//! Compiles shaders/*.comp to SPIR-V with glslc.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=shaders");
    for entry in std::fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "comp") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let dst = out.join(path.file_stem().unwrap()).with_extension("spv");
        let status = Command::new("glslc")
            .args(["--target-env=vulkan1.2", "-O", "-o"])
            .arg(&dst)
            .arg(&path)
            .status()
            .expect("glslc not found");
        assert!(status.success(), "glslc failed on {}", path.display());
    }
}
