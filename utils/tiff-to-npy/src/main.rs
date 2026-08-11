use std::env;
use std::path::PathBuf;
use tiff_to_npy::process_directory;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: {} <source_directory> <destination_directory>", args[0]);
        std::process::exit(1);
    }

    let src_dir = PathBuf::from(&args[1]);
    let dst_dir = PathBuf::from(&args[2]);

    if !src_dir.exists() || !src_dir.is_dir() {
        eprintln!("Error: Source directory {:?} does not exist or is not a directory.", src_dir);
        std::process::exit(1);
    }

    println!("Starting conversion from {:?} to {:?}", src_dir, dst_dir);

    if let Err(e) = process_directory(&src_dir, &dst_dir) {
        eprintln!("Error during processing: {}", e);
    } else {
        println!("Conversion completed successfully!");
    }
}
