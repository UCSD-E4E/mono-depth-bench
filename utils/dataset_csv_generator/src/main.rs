use csv::Writer;
use ndarray::Array2;
use ndarray_npy::read_npy;
use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

/// Strips 'depth' prefix and '.npy' extension to get a clean matching key.
/// E.g., 'depthT_S02951.npy' -> 'T_S02951'
fn extract_gt_key(path: &Path) -> Option<String> {
    let file_stem = path.file_stem()?.to_str()?;
    if let Some(stripped) = file_stem.strip_prefix("depth") {
        Some(stripped.to_string())
    } else {
        Some(file_stem.to_string())
    }
}

/// Strips extensions from the image file to get a clean matching key.
/// E.g., 'T_S02951.png' -> 'T_S02951'
fn extract_image_key(path: &Path) -> Option<String> {
    path.file_stem()?.to_str().map(|s| s.to_string())
}

/// Searches for the closest valid pixel (distance > 0.001m and finite) 
/// restricted ONLY to the top-left quadrant relative to the center.
fn find_closest_valid_pixel(
    array: &Array2<f32>,
    start_x: usize,
    start_y: usize,
    max_radius: usize,
) -> Option<(usize, usize, f32)> {
    // Top-left quadrant constraints:
    // Minimums go up and left (bounded by max_radius or 0)
    let x_min = start_x.saturating_sub(max_radius);
    let y_min = start_y.saturating_sub(max_radius);

    // Maximums stop exactly at the center coordinate
    let x_max = start_x;
    let y_max = start_y;

    let mut best_dist = f32::MAX;
    let mut best_pixel = None;

    for y in y_min..=y_max {
        for x in x_min..=x_max {
            let val = array[[y, x]];
            if val > 0.001 && val.is_finite() {
                // Calculate squared Euclidean distance to center
                let dx = x as f32 - start_x as f32;
                let dy = y as f32 - start_y as f32;
                let dist = dx * dx + dy * dy;

                if dist < best_dist {
                    best_dist = dist;
                    best_pixel = Some((x, y, val));
                }
            }
        }
    }
    best_pixel
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!(
            "Usage: {} <images_directory> <ground_truth_directory> <output_csv_path>",
            args[0]
        );
        std::process::exit(1);
    }

    let images_dir = PathBuf::from(&args[1]);
    let gt_dir = PathBuf::from(&args[2]);
    let output_csv = PathBuf::from(&args[3]);

    println!("Indexing Ground Truth directory...");
    let mut gt_map: HashMap<String, PathBuf> = HashMap::new();

    for entry in WalkDir::new(&gt_dir).into_iter().filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.is_file() {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if ext.eq_ignore_ascii_case("npy") {
                    if let Some(key) = extract_gt_key(path) {
                        gt_map.insert(key, path.to_path_buf());
                    }
                }
            }
        }
    }
    println!("Found {} ground truth .npy files.", gt_map.len());

    let mut wtr = Writer::from_path(&output_csv)?;
    wtr.write_record(&["image_path", "x", "y", "gt_depth_meters"])?;

    println!("Matching images and generating single-point coordinates...");
    let mut matched_count = 0;
    let mut invalid_count = 0;

    for entry in WalkDir::new(&images_dir).into_iter().filter_map(|e| e.ok()) {
        let img_path = entry.path();
        if img_path.is_file() {
            if let Some(ext) = img_path.extension().and_then(|s| s.to_str()) {
                let ext_lower = ext.to_lowercase();
                if ext_lower == "png" || ext_lower == "jpg" || ext_lower == "jpeg" {
                    if let Some(key) = extract_image_key(img_path) {
                        if let Some(gt_path) = gt_map.get(&key) {

                            let gt_array: Array2<f32> = match read_npy(gt_path) {
                                Ok(arr) => arr,
                                Err(e) => {
                                    eprintln!("Failed to read {:?}: {}", gt_path, e);
                                    continue;
                                }
                            };

                            let shape = gt_array.shape();
                            let height = shape[0];
                            let width = shape[1];

                            let center_x = width / 2;
                            let center_y = height / 2;

                            match find_closest_valid_pixel(&gt_array, center_x, center_y, 150) {
                                Some((x, y, valid_depth)) => {
                                    // Extract ONLY the file name (e.g. "T_S02951.png")
                                    let file_name = img_path
                                        .file_name()
                                        .and_then(|f| f.to_str())
                                        .unwrap_or("");

                                    wtr.write_record(&[
                                        file_name,
                                        &x.to_string(),
                                        &y.to_string(),
                                        &valid_depth.to_string(),
                                    ])?;

                                    matched_count += 1;
                                }
                                None => {
                                    println!("Warning: No valid depth found around center for image: {}", key);
                                    invalid_count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    wtr.flush()?;
    println!("--------------------------------------------------");
    println!("CSV Generation Complete!");
    println!("Successfully matched and mapped {} files.", matched_count);
    if invalid_count > 0 {
        println!("Skipped {} files due to massive invalid depth holes at center.", invalid_count);
    }
    println!("Saved annotations to: {:?}", output_csv);

    Ok(())
}
