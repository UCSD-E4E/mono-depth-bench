use clap::Parser;
use image::{DynamicImage, GenericImageView};
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Convert an RGB image and its metric depth map (.npy or image) into a textured 3D OBJ mesh.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Path to the input RGB texture image (PNG, JPG, etc.)
    #[arg(short, long)]
    image: PathBuf,

    /// Path to the metric depth map (.npy array, 16-bit PNG/TIFF, or 32-bit float TIFF/EXR)
    #[arg(short, long)]
    depth: PathBuf,

    /// Path to the output .obj file
    #[arg(short, long, default_value = "output.obj")]
    output: PathBuf,

    /// Multiplier to convert raw depth values to meters.
    /// Defaults to 1.0 for float depth maps (f16/f32/f64) and 0.001 for integer maps (mm -> m).
    #[arg(long)]
    depth_scale: Option<f32>,

    /// Horizontal field of view in degrees (used if --fx is not provided)
    #[arg(long, default_value_t = 60.0)]
    fov_x: f32,

    /// Camera focal length fx in pixels (overrides --fov-x)
    #[arg(long)]
    fx: Option<f32>,

    /// Camera focal length fy in pixels (defaults to fx)
    #[arg(long)]
    fy: Option<f32>,

    /// Principal point cx in pixels (defaults to image center)
    #[arg(long)]
    cx: Option<f32>,

    /// Principal point cy in pixels (defaults to image center)
    #[arg(long)]
    cy: Option<f32>,

    /// Pixel stride for mesh downsampling (1 = full resolution, 2 = half, etc.)
    #[arg(long, default_value_t = 1)]
    stride: usize,

    /// Minimum valid depth in meters
    #[arg(long, default_value_t = 0.01)]
    min_depth: f32,

    /// Maximum valid depth in meters
    #[arg(long, default_value_t = 100.0)]
    max_depth: f32,

    /// Max allowed relative depth jump across a triangle: (max_z - min_z) / min_z.
    /// Prevents stretched "web" triangles between foreground and background. Set 0 to disable.
    #[arg(long, default_value_t = 0.10)]
    max_rel_jump: f32,

    /// Also write per-vertex RGB colors (v x y z r g b) in addition to UV mapping
    #[arg(long, default_value_t = false)]
    vertex_colors: bool,
}

fn load_metric_depth(
    path: &Path,
    scale_override: Option<f32>,
) -> Result<(usize, usize, Vec<f32>, f32), Box<dyn Error>> {
    let is_npy = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("npy"))
        .unwrap_or(false);

    if is_npy {
        load_npy_depth(path, scale_override)
    } else {
        load_image_depth(path, scale_override)
    }
}

fn load_image_depth(
    path: &Path,
    scale_override: Option<f32>,
) -> Result<(usize, usize, Vec<f32>, f32), Box<dyn Error>> {
    let img = image::open(path)?;
    let (w, h) = img.dimensions();

    let (scale, data) = match img {
        DynamicImage::ImageLuma16(buf) => {
            let s = scale_override.unwrap_or(0.001);
            let d = buf.pixels().map(|p| p[0] as f32 * s).collect();
            (s, d)
        }
        DynamicImage::ImageLuma8(buf) => {
            let s = scale_override.unwrap_or(0.001);
            let d = buf.pixels().map(|p| p[0] as f32 * s).collect();
            (s, d)
        }
        DynamicImage::ImageRgb32F(buf) => {
            let s = scale_override.unwrap_or(1.0);
            let d = buf.pixels().map(|p| p[0] * s).collect();
            (s, d)
        }
        DynamicImage::ImageRgba32F(buf) => {
            let s = scale_override.unwrap_or(1.0);
            let d = buf.pixels().map(|p| p[0] * s).collect();
            (s, d)
        }
        other => {
            let s = scale_override.unwrap_or(0.001);
            let buf = other.to_luma16();
            let d = buf.pixels().map(|p| p[0] as f32 * s).collect();
            (s, d)
        }
    };

    Ok((w as usize, h as usize, data, scale))
}

fn find_field_after_colon<'a>(header: &'a str, key: &str) -> Result<&'a str, Box<dyn Error>> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let pos = header
        .find(&single)
        .or_else(|| header.find(&double))
        .ok_or_else(|| format!("NPY header missing field '{key}'"))?;
    let after_key = &header[pos + key.len() + 2..];
    let colon = after_key
        .find(':')
        .ok_or_else(|| format!("Malformed NPY header near '{key}'"))?;
    Ok(after_key[colon + 1..].trim_start())
}

fn extract_str_field<'a>(header: &'a str, key: &str) -> Result<&'a str, Box<dyn Error>> {
    let rest = find_field_after_colon(header, key)?;
    let quote = rest
        .chars()
        .next()
        .filter(|&c| c == '\'' || c == '"')
        .ok_or_else(|| format!("Expected quoted string for NPY field '{key}'"))?;
    let inner = &rest[1..];
    let end = inner
        .find(quote)
        .ok_or_else(|| format!("Unterminated string for NPY field '{key}'"))?;
    Ok(&inner[..end])
}

fn extract_bool_field(header: &str, key: &str) -> Result<bool, Box<dyn Error>> {
    let rest = find_field_after_colon(header, key)?;
    if rest.starts_with("True") {
        Ok(true)
    } else if rest.starts_with("False") {
        Ok(false)
    } else {
        Err(format!("Invalid boolean for NPY field '{key}'").into())
    }
}

fn extract_shape(header: &str) -> Result<Vec<usize>, Box<dyn Error>> {
    let rest = find_field_after_colon(header, "shape")?;
    let open = rest
        .find('(')
        .ok_or("Expected '(' in NPY 'shape' field")?;
    let close = rest[open + 1..]
        .find(')')
        .ok_or("Expected ')' in NPY 'shape' field")?;
    let inside = &rest[open + 1..open + 1 + close];

    let mut shape = Vec::new();
    for part in inside.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            shape.push(trimmed.parse::<usize>()?);
        }
    }
    Ok(shape)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 0x1f {
        sign | (0xff << 23) | (frac << 13)
    } else {
        let f32_exp = (exp + 127 - 15) << 23;
        sign | f32_exp | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn load_npy_depth(
    path: &Path,
    scale_override: Option<f32>,
) -> Result<(usize, usize, Vec<f32>, f32), Box<dyn Error>> {
    let buf = fs::read(path)?;
    if buf.len() < 10 || &buf[0..6] != b"\x93NUMPY" {
        return Err("Not a valid .npy file (missing \\x93NUMPY magic header).".into());
    }

    let major = buf[6];
    let (header_len, header_start) = match major {
        1 => (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10usize),
        2 | 3 => {
            if buf.len() < 12 {
                return Err("Truncated .npy v2/v3 header.".into());
            }
            (
                u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize,
                12usize,
            )
        }
        v => return Err(format!("Unsupported .npy format version {v}.").into()),
    };

    let data_start = header_start
        .checked_add(header_len)
        .ok_or("Invalid .npy header length")?;
    if buf.len() < data_start {
        return Err("Truncated .npy header.".into());
    }

    let header = std::str::from_utf8(&buf[header_start..data_start])?;
    let descr = extract_str_field(header, "descr")?;
    let fortran_order = extract_bool_field(header, "fortran_order")?;
    let raw_shape = extract_shape(header)?;

    // Squeeze singleton batch/channel dimensions like (1, H, W), (H, W, 1), or (1, 1, H, W)
    let dims: Vec<usize> = raw_shape.iter().copied().filter(|&d| d != 1).collect();
    if dims.len() != 2 {
        return Err(format!(
            "Expected a 2D depth array (or squeezable to 2D), got shape {raw_shape:?}"
        )
            .into());
    }
    let (h, w) = (dims[0], dims[1]);

    let mut chars = descr.chars();
    let endian = chars.next().ok_or("Empty NPY descr")?;
    let dtype = chars.as_str();
    let le = match endian {
        '<' | '|' => true,
        '>' => false,
        '=' => cfg!(target_endian = "little"),
        _ => return Err(format!("Unsupported NPY endianness specifier: '{endian}'").into()),
    };

    let elem_size: usize = match dtype {
        "u1" => 1,
        "f2" | "u2" | "i2" => 2,
        "f4" | "u4" | "i4" => 4,
        "f8" => 8,
        _ => return Err(format!("Unsupported NPY dtype '{descr}'").into()),
    };

    let is_float = matches!(dtype, "f2" | "f4" | "f8");
    let scale = scale_override.unwrap_or(if is_float { 1.0 } else { 0.001 });

    let elem_count = h.checked_mul(w).ok_or("Depth dimensions overflow")?;
    let total_bytes = elem_count
        .checked_mul(elem_size)
        .ok_or("Depth byte size overflow")?;
    let payload = &buf[data_start..];
    if payload.len() < total_bytes {
        return Err(format!(
            "Truncated .npy payload: expected {total_bytes} bytes, found {}",
            payload.len()
        )
            .into());
    }

    let mut raw = Vec::with_capacity(elem_count);
    for chunk in payload[..total_bytes].chunks_exact(elem_size) {
        let val: f32 = match dtype {
            "f4" => {
                let b = [chunk[0], chunk[1], chunk[2], chunk[3]];
                if le { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
            }
            "f8" => {
                let b = [
                    chunk[0], chunk[1], chunk[2], chunk[3],
                    chunk[4], chunk[5], chunk[6], chunk[7],
                ];
                (if le { f64::from_le_bytes(b) } else { f64::from_be_bytes(b) }) as f32
            }
            "f2" => {
                let b = [chunk[0], chunk[1]];
                let bits = if le { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) };
                f16_to_f32(bits)
            }
            "u2" => {
                let b = [chunk[0], chunk[1]];
                (if le { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) }) as f32
            }
            "i2" => {
                let b = [chunk[0], chunk[1]];
                (if le { i16::from_le_bytes(b) } else { i16::from_be_bytes(b) }) as f32
            }
            "u4" => {
                let b = [chunk[0], chunk[1], chunk[2], chunk[3]];
                (if le { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) }) as f32
            }
            "i4" => {
                let b = [chunk[0], chunk[1], chunk[2], chunk[3]];
                (if le { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) }) as f32
            }
            "u1" => chunk[0] as f32,
            _ => unreachable!(),
        };
        raw.push(val * scale);
    }

    let data = if fortran_order {
        let mut row_major = vec![0.0_f32; elem_count];
        for y in 0..h {
            for x in 0..w {
                row_major[y * w + x] = raw[x * h + y];
            }
        }
        row_major
    } else {
        raw
    };

    Ok((w, h, data, scale))
}

#[inline]
fn valid_triangle(z1: f32, z2: f32, z3: f32, max_rel_jump: f32) -> bool {
    if max_rel_jump <= 0.0 {
        return true;
    }
    let min_z = z1.min(z2).min(z3);
    let max_z = z1.max(z2).max(z3);
    (max_z - min_z) / min_z <= max_rel_jump
}

fn try_push_triangle(
    triangles: &mut Vec<[usize; 3]>,
    a: (Option<usize>, f32),
    b: (Option<usize>, f32),
    c: (Option<usize>, f32),
    max_rel_jump: f32,
) {
    if let (Some(ia), Some(ib), Some(ic)) = (a.0, b.0, c.0) {
        if valid_triangle(a.1, b.1, c.1, max_rel_jump) {
            triangles.push([ia, ib, ic]);
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let stride = args.stride.max(1);

    if !args.image.exists() {
        return Err(format!("RGB image not found: {}", args.image.display()).into());
    }

    let (w, h, depth, used_scale) = load_metric_depth(&args.depth, args.depth_scale)?;
    if w == 0 || h == 0 {
        return Err("Depth map has zero dimensions.".into());
    }

    let rgb_img = if args.vertex_colors {
        Some(image::open(&args.image)?.to_rgb8())
    } else {
        None
    };

    // Camera intrinsics (pinhole model)
    let fx = args
        .fx
        .unwrap_or_else(|| (w as f32) / (2.0 * (args.fov_x.to_radians() / 2.0).tan()));
    let fy = args.fy.unwrap_or(fx);
    let cx = args.cx.unwrap_or((w.saturating_sub(1) as f32) * 0.5);
    let cy = args.cy.unwrap_or((h.saturating_sub(1) as f32) * 0.5);

    println!(
        "Depth: {}x{} (scale={}), stride={}, fx={:.2}, fy={:.2}, cx={:.2}, cy={:.2}",
        w, h, used_scale, stride, fx, fy, cx, cy
    );

    // 1. Build vertices
    let gw = (w - 1) / stride + 1;
    let gh = (h - 1) / stride + 1;

    let mut grid_to_vid: Vec<Option<usize>> = vec![None; gw * gh];
    let mut grid_depth: Vec<f32> = vec![0.0; gw * gh];

    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(gw * gh);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(gw * gh);
    let mut colors: Vec<[f32; 3]> = if rgb_img.is_some() {
        Vec::with_capacity(gw * gh)
    } else {
        Vec::new()
    };

    let w_norm = w.saturating_sub(1).max(1) as f32;
    let h_norm = h.saturating_sub(1).max(1) as f32;

    for gy in 0..gh {
        let py = gy * stride;
        for gx in 0..gw {
            let px = gx * stride;
            let z = depth[py * w + px];

            if !z.is_finite() || z < args.min_depth || z > args.max_depth {
                continue;
            }

            let x3d = ((px as f32) - cx) * z / fx;
            let y3d = -((py as f32) - cy) * z / fy;
            let z3d = -z;

            let u_tex = (px as f32) / w_norm;
            let v_tex = 1.0 - ((py as f32) / h_norm);

            let vid = positions.len();
            positions.push([x3d, y3d, z3d]);
            uvs.push([u_tex, v_tex]);

            if let Some(ref rgb) = rgb_img {
                let (rw, rh) = rgb.dimensions();
                let rx = ((u_tex * rw.saturating_sub(1) as f32).round() as u32).min(rw - 1);
                let ry =
                    (((1.0 - v_tex) * rh.saturating_sub(1) as f32).round() as u32).min(rh - 1);
                let p = rgb.get_pixel(rx, ry);
                colors.push([
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                ]);
            }

            let idx = gy * gw + gx;
            grid_to_vid[idx] = Some(vid);
            grid_depth[idx] = z;
        }
    }

    // 2. Build triangles with adaptive diagonal splitting
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(gw.saturating_sub(1) * gh.saturating_sub(1) * 2);
    for gy in 0..gh.saturating_sub(1) {
        for gx in 0..gw.saturating_sub(1) {
            let i_tl = gy * gw + gx;
            let i_tr = gy * gw + (gx + 1);
            let i_bl = (gy + 1) * gw + gx;
            let i_br = (gy + 1) * gw + (gx + 1);

            let tl = (grid_to_vid[i_tl], grid_depth[i_tl]);
            let tr = (grid_to_vid[i_tr], grid_depth[i_tr]);
            let bl = (grid_to_vid[i_bl], grid_depth[i_bl]);
            let br = (grid_to_vid[i_br], grid_depth[i_br]);

            let split_tl_br = (tl.1 - br.1).abs() < (tr.1 - bl.1).abs();

            if split_tl_br {
                try_push_triangle(&mut triangles, tl, bl, br, args.max_rel_jump);
                try_push_triangle(&mut triangles, tl, br, tr, args.max_rel_jump);
            } else {
                try_push_triangle(&mut triangles, tl, bl, tr, args.max_rel_jump);
                try_push_triangle(&mut triangles, tr, bl, br, args.max_rel_jump);
            }
        }
    }

    // 3. Compute smooth area-weighted vertex normals
    let mut normals = vec![[0.0_f32; 3]; positions.len()];
    for &[ia, ib, ic] in &triangles {
        let a = positions[ia];
        let b = positions[ib];
        let c = positions[ic];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for &idx in &[ia, ib, ic] {
            normals[idx][0] += n[0];
            normals[idx][1] += n[1];
            normals[idx][2] += n[2];
        }
    }
    for n in &mut normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-12 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            *n = [0.0, 0.0, 1.0];
        }
    }

    // 4. Write the .mtl file
    let mtl_path = args.output.with_extension("mtl");
    let mtl_filename = mtl_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("material.mtl");

    let tex_ref = if args.image.parent() == args.output.parent() {
        args.image
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| args.image.to_string_lossy().into_owned())
    } else {
        args.image.to_string_lossy().into_owned()
    };

    {
        let mut mtl = BufWriter::new(File::create(&mtl_path)?);
        writeln!(mtl, "newmtl depth_material")?;
        writeln!(mtl, "Ka 1.000 1.000 1.000")?;
        writeln!(mtl, "Kd 1.000 1.000 1.000")?;
        writeln!(mtl, "Ks 0.000 0.000 0.000")?;
        writeln!(mtl, "d 1.0")?;
        writeln!(mtl, "illum 1")?;
        writeln!(mtl, "map_Kd {tex_ref}")?;
        mtl.flush()?;
    }

    // 5. Write the .obj file
    let mut obj = BufWriter::new(File::create(&args.output)?);
    writeln!(obj, "# Generated by depth2obj")?;
    writeln!(obj, "mtllib {mtl_filename}")?;
    writeln!(obj, "usemtl depth_material")?;

    if !colors.is_empty() {
        for (p, c) in positions.iter().zip(colors.iter()) {
            writeln!(
                obj,
                "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}",
                p[0], p[1], p[2], c[0], c[1], c[2]
            )?;
        }
    } else {
        for p in &positions {
            writeln!(obj, "v {:.6} {:.6} {:.6}", p[0], p[1], p[2])?;
        }
    }

    for uv in &uvs {
        writeln!(obj, "vt {:.6} {:.6}", uv[0], uv[1])?;
    }

    for n in &normals {
        writeln!(obj, "vn {:.6} {:.6} {:.6}", n[0], n[1], n[2])?;
    }

    for &[ia, ib, ic] in &triangles {
        let (a, b, c) = (ia + 1, ib + 1, ic + 1);
        writeln!(obj, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")?;
    }

    obj.flush()?;

    println!(
        "Wrote {} vertices and {} triangles to {} (material: {})",
        positions.len(),
        triangles.len(),
        args.output.display(),
        mtl_path.display()
    );

    Ok(())
}
