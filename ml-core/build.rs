use std::env;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);

    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .file_descriptor_set_path(out_dir.join("ml_descriptor.bin"))
        .compile(&["proto/ml.proto"], &["proto"])?;

    println!("cargo:rerun-if-changed=proto/ml.proto");

    Ok(())
}
