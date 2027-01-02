//! Core path-confinement, bounded-reader, and Unix descriptor-relative filesystem tests.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use crate::{
    FsError, TMP_SEQ, file_matches_bytes, normalize_root_anchor, read_regular_file,
    split_relative_entry_path,
};
#[cfg(not(miri))]
use crate::{
    PrivateTempDir, ensure_regular_durable_under, exists_regular_under, matches_regular_under,
    read_regular_nofollow, read_regular_under, write_atomic_nofollow, write_atomic_under,
};

pub(crate) fn test_root(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rime_fs_test_{tag}_{}_{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn path_validation_and_root_normalization_rejects_traversal_and_separators() {
    let (subs, name) = split_relative_entry_path(Path::new("verdicts/entry.bin")).unwrap();
    assert_eq!(subs, vec![OsStr::new("verdicts")]);
    assert_eq!(name, OsStr::new("entry.bin"));

    for bad in ["", "a/", "../x", "a/../b", "./x", "/abs/x"] {
        assert!(
            matches!(
                split_relative_entry_path(Path::new(bad)),
                Err(FsError::Refused(_))
            ),
            "expected refusal for {bad:?}"
        );
    }
    assert_eq!(
        normalize_root_anchor(Path::new("/tmp/cache///")),
        PathBuf::from("/tmp/cache")
    );
    assert_eq!(
        normalize_root_anchor(Path::new("/tmp/cache/.")),
        PathBuf::from("/tmp/cache")
    );
    assert_eq!(
        normalize_root_anchor(Path::new("/tmp/cache/././")),
        PathBuf::from("/tmp/cache")
    );
    assert_eq!(
        normalize_root_anchor(Path::new("./cache/.")),
        PathBuf::from("./cache")
    );
    assert_eq!(normalize_root_anchor(Path::new("/.")), PathBuf::from("/"));
    assert_eq!(normalize_root_anchor(Path::new("")), PathBuf::from("."));
}

#[test]
fn read_regular_file_enforces_size_bounds() {
    let p = test_root("read_regular");
    std::fs::create_dir_all(&p).unwrap();
    let sample = p.join("sample.bin");
    let payload = b"bounded-reader-payload-0123456789";
    std::fs::write(&sample, payload).unwrap();
    let f1 = std::fs::File::open(&sample).unwrap();
    assert_eq!(read_regular_file(f1, Some(payload.len())).unwrap(), payload);
    let f2 = std::fs::File::open(&sample).unwrap();
    assert!(matches!(
        read_regular_file(f2, Some(payload.len() - 1)),
        Err(FsError::Refused(_))
    ));
    // Streaming byte-match checks exact equality, interior mismatch, shorter, and longer
    // payloads across multiple stack-buffer chunks without allocating a full-file copy.
    let large: Vec<u8> = (0..(40 * 1024 + 17)).map(|i| (i % 251) as u8).collect();
    let large_path = p.join("large.bin");
    std::fs::write(&large_path, &large).unwrap();
    assert!(file_matches_bytes(std::fs::File::open(&large_path).unwrap(), &large).unwrap());
    let mut flipped = large.clone();
    flipped[20_000] ^= 0x01;
    assert!(!file_matches_bytes(std::fs::File::open(&large_path).unwrap(), &flipped).unwrap());
    assert!(
        !file_matches_bytes(
            std::fs::File::open(&large_path).unwrap(),
            &large[..large.len() - 1]
        )
        .unwrap()
    );
    let mut longer = large.clone();
    longer.push(0x55);
    assert!(!file_matches_bytes(std::fs::File::open(&large_path).unwrap(), &longer).unwrap());
    std::fs::remove_dir_all(&p).unwrap();
}

// Miri has no descriptor-relative directory syscalls. Native CI exercises
// those against the OS, including replacement of a pinned directory.
#[cfg(not(miri))]
#[test]
fn private_directory_drops_only_its_own_contents() {
    let scratch = test_root("priv_tmp");
    let created_path = {
        let tmp_dir = PrivateTempDir::new_in(&scratch, "dew-tool").unwrap();
        let p = tmp_dir.path().to_path_buf();
        assert!(p.is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
        std::fs::write(p.join("inside"), b"private").unwrap();
        p
    };
    assert!(
        !created_path.exists(),
        "PrivateTempDir must remove itself on Drop"
    );
    assert!(matches!(
        PrivateTempDir::new_in(&scratch, "../bad"),
        Err(FsError::Refused(_))
    ));
    let owned = PrivateTempDir::new_in(&scratch, "tool").unwrap();
    let path = owned.path().to_owned();
    std::fs::rename(&path, scratch.join("moved")).unwrap();
    std::fs::create_dir(&path).unwrap();
    std::fs::write(path.join("unrelated"), b"keep").unwrap();
    drop(owned);
    assert_eq!(std::fs::read(path.join("unrelated")).unwrap(), b"keep");
    let _ = std::fs::remove_dir_all(&scratch);
}

#[cfg(not(miri))]
#[test]
fn roundtrip_bounds_existence_and_non_regular_refusal() {
    let root = test_root("roundtrip");
    let rel = Path::new("nested/entry.bin");
    assert!(!exists_regular_under(&root, rel).unwrap());
    assert!(matches!(
        read_regular_under(&root, rel, None),
        Err(FsError::NotFound(_))
    ));

    let payload = b"rime-fs-atomic-payload-0123456789";
    assert!(!matches_regular_under(&root, rel, payload).unwrap());
    ensure_regular_durable_under(&root, rel, payload).unwrap();
    assert!(exists_regular_under(&root, rel).unwrap());
    assert!(matches_regular_under(&root, rel, payload).unwrap());
    // Warm matching publication completes durable handoff cleanly without clobbering contents.
    ensure_regular_durable_under(&root, rel, payload).unwrap();
    assert!(!matches_regular_under(&root, rel, b"different").unwrap());
    // Mismatched bytes repair atomically through the same durable entry point.
    let updated = b"rime-fs-atomic-updated-payload-9876543210";
    ensure_regular_durable_under(&root, rel, updated).unwrap();
    assert_eq!(read_regular_under(&root, rel, None).unwrap(), updated);
    write_atomic_under(&root, rel, payload).unwrap();
    assert_eq!(read_regular_under(&root, rel, None).unwrap(), payload);
    assert_eq!(
        read_regular_under(&root, rel, Some(payload.len())).unwrap(),
        payload
    );
    assert!(matches!(
        read_regular_under(&root, rel, Some(payload.len() - 1)),
        Err(FsError::Refused(_))
    ));

    // Directory and trailing separator paths are refused on both read and write.
    let dir_path = root.join("nested");
    assert!(matches!(
        read_regular_nofollow(&dir_path, None),
        Err(FsError::Refused(_))
    ));
    assert!(matches!(
        write_atomic_nofollow(&dir_path, payload),
        Err(FsError::Refused(_))
    ));
    assert!(matches!(
        write_atomic_nofollow(Path::new("trailing/"), payload),
        Err(FsError::Refused(_))
    ));

    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(all(unix, not(miri)))]
#[test]
fn unix_pins_root_refuses_links_at_every_level_and_preserves_write_only_modes() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let base = test_root("unix_confined");
    let real_root = base.join("real_store");
    let outside_root = base.join("outside_store");
    std::fs::create_dir_all(real_root.join("verdicts")).unwrap();
    std::fs::create_dir_all(outside_root.join("verdicts")).unwrap();

    let outside_file = outside_root.join("verdicts/target.bin");
    std::fs::write(&outside_file, b"original-outside").unwrap();

    // 1. Legitimate symlink ABOVE the configured store root is allowed.
    let host_link = base.join("host_alias");
    symlink(&real_root, &host_link).unwrap();
    let store_below_host_link = host_link.join("child_store");
    write_atomic_under(&store_below_host_link, Path::new("verdicts/ok.bin"), b"ok").unwrap();
    assert_eq!(
        read_regular_under(&store_below_host_link, Path::new("verdicts/ok.bin"), None).unwrap(),
        b"ok"
    );

    // 2. Configured store root ITSELF being a symlink (even with a real `verdicts/` beneath it,
    //    and even with trailing `/` or `/.` or `/./.`) is refused on both read and write without
    //    mutating target.
    let linked_store_root = base.join("linked_store_root");
    symlink(&outside_root, &linked_store_root).unwrap();
    for root_variant in [
        linked_store_root.clone(),
        PathBuf::from(format!("{}/", linked_store_root.display())),
        PathBuf::from(format!("{}/.", linked_store_root.display())),
        PathBuf::from(format!("{}/./.", linked_store_root.display())),
    ] {
        assert!(matches!(
            read_regular_under(&root_variant, Path::new("verdicts/target.bin"), None),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_under(&root_variant, Path::new("verdicts/target.bin"), b"mutated"),
            Err(FsError::Refused(_))
        ));
    }
    assert_eq!(std::fs::read(&outside_file).unwrap(), b"original-outside");

    // 3. Managed child directory (`verdicts/`) being a symlink under a real root is refused.
    let root_with_linked_sub = base.join("root_linked_sub");
    std::fs::create_dir_all(&root_with_linked_sub).unwrap();
    symlink(
        outside_root.join("verdicts"),
        root_with_linked_sub.join("verdicts"),
    )
    .unwrap();
    assert!(matches!(
        read_regular_under(&root_with_linked_sub, Path::new("verdicts/target.bin"), None),
        Err(FsError::Refused(_))
    ));
    assert!(matches!(
        write_atomic_under(
            &root_with_linked_sub,
            Path::new("verdicts/target.bin"),
            b"mutated"
        ),
        Err(FsError::Refused(_))
    ));
    assert_eq!(std::fs::read(&outside_file).unwrap(), b"original-outside");

    // 4. Entry file itself being a symlink under a real root + subdir is refused.
    let linked_file = real_root.join("verdicts/link.bin");
    symlink(&outside_file, &linked_file).unwrap();
    assert!(matches!(
        read_regular_under(&real_root, Path::new("verdicts/link.bin"), None),
        Err(FsError::Refused(_))
    ));
    assert!(matches!(
        exists_regular_under(&real_root, Path::new("verdicts/link.bin")),
        Err(FsError::Refused(_))
    ));
    assert!(matches!(
        write_atomic_under(&real_root, Path::new("verdicts/link.bin"), b"mutated"),
        Err(FsError::Refused(_))
    ));
    assert_eq!(std::fs::read(&outside_file).unwrap(), b"original-outside");

    // 5. Broken symlink root is refused without creating its target.
    let missing_target = base.join("never_created");
    let broken_root = base.join("broken_root");
    symlink(&missing_target, &broken_root).unwrap();
    assert!(matches!(
        write_atomic_under(&broken_root, Path::new("verdicts/x.bin"), b"data"),
        Err(FsError::Refused(_))
    ));
    assert!(!missing_target.exists());

    // 6. Atomic overwrite preserves restricted modes including 0600, read-only 0400,
    //    write-only 0200, and 0000 (via fstatat AT_SYMLINK_NOFOLLOW, never widening to 0644).
    for expected_mode in [0o600u32, 0o400u32, 0o200u32, 0o000u32] {
        let rel_name = format!("verdicts/mode_{expected_mode:o}.bin");
        let rel = Path::new(&rel_name);
        let p = real_root.join(rel);
        std::fs::write(&p, b"old-torn").unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(expected_mode)).unwrap();
        write_atomic_under(&real_root, rel, b"repaired-body").unwrap();
        let actual = std::fs::symlink_metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            actual, expected_mode,
            "mode {expected_mode:o} was altered to {actual:o} on overwrite"
        );
        // Restore read bit temporarily to verify the written payload bytes.
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            read_regular_under(&real_root, rel, None).unwrap(),
            b"repaired-body"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(not(miri))]
#[test]
fn concurrent_writers_leave_valid_payload_and_zero_stray_tmps() {
    let root = test_root("concurrent");
    let rel = Path::new("verdicts/shared.bin");
    let mut handles = Vec::with_capacity(8);
    for tid in 0..8usize {
        let r = root.clone();
        handles.push(std::thread::spawn(move || {
            let body = format!("writer-{tid:02}-{}", "a".repeat(48));
            for _ in 0..12 {
                write_atomic_under(&r, rel, body.as_bytes()).unwrap();
                let read_back = read_regular_under(&r, rel, None).unwrap();
                assert!(read_back.starts_with(b"writer-"));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let leftover_tmps: Vec<_> = std::fs::read_dir(root.join("verdicts"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(
        leftover_tmps.is_empty(),
        "leftover tmp files: {leftover_tmps:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}
