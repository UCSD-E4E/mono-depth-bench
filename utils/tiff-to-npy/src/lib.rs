use ndarray::Array2;
use ndarray_npy::write_npy;
use std::fs;
use std::path::Path;
use tiff::decoder::{Decoder, DecodingResult};
use walkdir::WalkDir;
use rayon::prelude::*;

/// Reads a grayscale TIFF depth map and converts it into a 2D f32 ndarray.
pub fn read_tiff_to_ndarray(path: &Path) -> Result<Array2<f32>, Box<dyn std::error::Error>> {
    let file = fs::File::open(path)?;
    let mut decoder = Decoder::new(file)?;

    let (width, height) = decoder.dimensions()?;
    let data = decoder.read_image()?;

    let vec_f32: Vec<f32> = match data {
        DecodingResult::F32(v) => v,
        DecodingResult::U16(v) => v.into_iter().map(|val| val as f32).collect(),
        DecodingResult::U8(v) => v.into_iter().map(|val| val as f32).collect(),
        _ => return Err(format!("Unsupported TIFF format in file: {:?}", path).into()),
    };

    let array = Array2::from_shape_vec((height as usize, width as usize), vec_f32)?;
    Ok(array)
}

/// Recursively processes directories to convert .tif files to .npy
pub fn process_directory(src_dir: &Path, dst_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut files_to_process = Vec::new();

    for entry in WalkDir::new(src_dir).into_iter().filter_map(|e| e.ok()) {
        let path = entry.path();

        if path.is_file() {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if ext.eq_ignore_ascii_case("tif") || ext.eq_ignore_ascii_case("tiff") {
                    files_to_process.push(path.to_path_buf());
                }
            }
        }
    }

    files_to_process.par_iter().for_each(|path| {
        let relative_path = match path.strip_prefix(src_dir) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Failed to strip prefix for {:?}: {}", path, e);
                return;
            }
        };
        let mut out_path = dst_dir.join(relative_path);
        out_path.set_extension("npy");

        if let Some(parent) = out_path.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                eprintln!("Failed to create directory {:?}: {}", parent, e);
                return;
            }
        }

        match read_tiff_to_ndarray(path) {
            Ok(array) => {
                if let Err(e) = write_npy(&out_path, &array) {
                    eprintln!("Failed to write npy for {:?}: {}", out_path, e);
                }
            }
            Err(e) => {
                eprintln!("Failed to convert {:?}: {}", path, e);
            }
        }
    });

    Ok(())
}
