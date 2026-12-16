//! Extract the stored tensor record from the checkpoint's PyTorch container.
//! The pickle in the archive is never deserialized.
use anyhow::{Context, Result, ensure};

pub(super) fn tensor(archive: &[u8], expected_size: usize) -> Result<&[u8]> {
    let end = archive
        .get(archive.len().saturating_sub(22)..)
        .filter(|end| end.len() == 22 && end.starts_with(b"PK\x05\x06"))
        .context("missing silence archive directory")?;
    ensure!(
        end[4..8] == [0; 4] && end[20..22] == [0; 2] && short(end, 8) == short(end, 10),
        "unsupported silence archive directory"
    );
    let offset = word(end, 16);
    let mut directory = archive
        .get(offset..offset + word(end, 12))
        .context("truncated silence archive directory")?;
    let mut storage = None;
    let mut byteorder = None;
    for _ in 0..short(end, 10) {
        let header = directory
            .get(..46)
            .filter(|header| header.starts_with(b"PK\x01\x02"))
            .context("invalid silence archive record")?;
        let name_len = short(header, 28);
        let name = directory
            .get(46..46 + name_len)
            .context("truncated record name")?;
        if matches!(name, b"silence_latent/data/0" | b"silence_latent/byteorder") {
            let size = word(header, 24);
            ensure!(
                short(header, 10) == 0 && short(header, 8) & 1 == 0 && word(header, 20) == size,
                "expected an uncompressed silence archive record"
            );
            let local = word(header, 42);
            let record = archive
                .get(local..local + 30)
                .filter(|record| record.starts_with(b"PK\x03\x04"))
                .context("invalid silence archive local header")?;
            let start = local + 30 + short(record, 26) + short(record, 28);
            let data = archive
                .get(start..start + size)
                .context("truncated silence archive record")?;
            let target = if name.ends_with(b"/0") {
                &mut storage
            } else {
                &mut byteorder
            };
            ensure!(
                target.replace(data).is_none(),
                "duplicate silence archive record"
            );
        }
        directory = directory
            .get(46 + name_len + short(header, 30) + short(header, 32)..)
            .context("truncated silence archive directory")?;
    }
    ensure!(
        byteorder == Some(b"little"),
        "unsupported silence tensor byte order"
    );
    storage
        .filter(|storage| storage.len() == expected_size)
        .context("invalid silence tensor storage size")
}

fn short(bytes: &[u8], offset: usize) -> usize {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap()).into()
}

fn word(bytes: &[u8], offset: usize) -> usize {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize
}
