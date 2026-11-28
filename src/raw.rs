use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

#[derive(Debug)]
pub struct RawMatrix<T> {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<T>,
}

pub fn read_f32(
    path: impl AsRef<Path>,
    cols: usize,
    max_rows: Option<usize>,
) -> io::Result<RawMatrix<f32>> {
    read_raw(path, cols, max_rows, 4, |bytes| {
        f32::from_le_bytes(bytes.try_into().unwrap())
    })
}

pub fn read_f64(
    path: impl AsRef<Path>,
    cols: usize,
    max_rows: Option<usize>,
) -> io::Result<RawMatrix<f64>> {
    read_raw(path, cols, max_rows, 8, |bytes| {
        f64::from_le_bytes(bytes.try_into().unwrap())
    })
}

fn read_raw<T>(
    path: impl AsRef<Path>,
    cols: usize,
    max_rows: Option<usize>,
    item_size: usize,
    decode: impl Fn(&[u8]) -> T,
) -> io::Result<RawMatrix<T>> {
    if cols == 0 {
        return Err(invalid("column count must be greater than zero"));
    }
    let mut file = File::open(path)?;
    let byte_len = usize::try_from(file.metadata()?.len())
        .map_err(|_| invalid("file is too large to address"))?;
    let row_bytes = cols
        .checked_mul(item_size)
        .ok_or_else(|| invalid("row size overflow"))?;
    if byte_len % row_bytes != 0 {
        return Err(invalid(format!(
            "file length {byte_len} is not a whole number of {row_bytes}-byte rows"
        )));
    }
    let rows = byte_len / row_bytes;
    if rows == 0 {
        return Err(invalid("array must contain at least one row"));
    }
    let loaded_rows = max_rows.map_or(rows, |limit| rows.min(limit));
    let value_count = loaded_rows
        .checked_mul(cols)
        .ok_or_else(|| invalid("array size overflow"))?;
    let byte_count = value_count
        .checked_mul(item_size)
        .ok_or_else(|| invalid("array byte size overflow"))?;
    let mut bytes = vec![0; byte_count];
    file.read_exact(&mut bytes)?;
    let values = bytes.chunks_exact(item_size).map(decode).collect();
    Ok(RawMatrix { rows, cols, values })
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn reads_f32_and_f64_infers_rows_and_limits_loaded_prefix() {
        let base = std::env::temp_dir().join(format!("cadeia-raw-{}", std::process::id()));
        let f32_path = base.with_extension("f32");
        let f64_path = base.with_extension("f64");
        {
            let mut file = File::create(&f32_path).unwrap();
            for value in [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
                file.write_all(&value.to_le_bytes()).unwrap();
            }
        }
        {
            let mut file = File::create(&f64_path).unwrap();
            for value in [1.0_f64, 2.0, 3.0, 4.0] {
                file.write_all(&value.to_le_bytes()).unwrap();
            }
        }
        let a = read_f32(&f32_path, 2, Some(2)).unwrap();
        assert_eq!((a.rows, a.cols), (3, 2));
        assert_eq!(a.values, vec![1.0, 2.0, 3.0, 4.0]);
        let b = read_f64(&f64_path, 2, None).unwrap();
        assert_eq!((b.rows, b.cols), (2, 2));
        assert_eq!(b.values, vec![1.0, 2.0, 3.0, 4.0]);
        std::fs::remove_file(f32_path).unwrap();
        std::fs::remove_file(f64_path).unwrap();
    }

    #[test]
    fn rejects_incomplete_rows() {
        let path =
            std::env::temp_dir().join(format!("cadeia-raw-invalid-{}.bin", std::process::id()));
        File::create(&path).unwrap().write_all(&[0; 9]).unwrap();
        assert_eq!(
            read_f32(&path, 2, Some(1)).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        std::fs::remove_file(path).unwrap();
    }
}
