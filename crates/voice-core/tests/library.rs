use std::fs;
use voice_core::{Library, Recording, write_output};
const PASS: &str = "synthetic passphrase";
fn source(dir: &std::path::Path) -> Recording {
    let path = dir.join("synthetic.wav");
    let mut samples = vec![0.25; 48000];
    samples[..8000].fill(-0.25);
    write_output(&path, 8000, &samples).unwrap();
    Recording::open(&path).unwrap()
}
#[test]
fn selected_only_reload_switch_replace_delete() {
    let root = tempfile::tempdir().unwrap();
    let mut rec = source(root.path());
    let dir = root.path().join("private");
    assert_eq!(rec.max_start_ms().unwrap(), 1000);
    assert!(rec.select(1001, true).is_err());
    assert!(rec.select(0, false).is_err());
    let clip = rec.select(1000, true).unwrap();
    assert_eq!(clip.samples().len(), 40000);
    assert!(clip.samples().iter().all(|x| *x > 0.));
    let mut lib = Library::open(&dir, PASS).unwrap();
    assert!(lib.current().is_err());
    assert!(Library::open(&dir, PASS).is_err());
    let a = lib.add("声音 Alpha", clip, true).unwrap();
    let stale = lib.begin();
    let b = lib.add("Beta", rec.select(0, true).unwrap(), true).unwrap();
    assert!(stale.cancelled());
    assert!(lib.rename(" 声音 ALPHA ").is_err());
    assert!(lib.rename("\n").is_err());
    lib.select(a).unwrap();
    lib.levels(0, 98).unwrap();
    assert!(lib.levels(101, 99).is_err());
    lib.rename("本地 Private").unwrap();
    lib.remember_devices("USB mic".into(), "Phones".into())
        .unwrap();
    assert_eq!(lib.search("PRIV").count(), 1);
    let old = lib.begin();
    lib.replace(rec.select(0, true).unwrap()).unwrap();
    assert!(old.cancelled());
    let path = dir.join("voices.vmv");
    let bytes = fs::read(&path).unwrap();
    assert!(!bytes.windows(7).any(|s| s == b"Private"));
    assert!(bytes.len() < 321000);
    lib.add("temporary", rec.select(0, true).unwrap(), false)
        .unwrap();
    lib.levels(7, 8).unwrap();
    assert_eq!(bytes, fs::read(&path).unwrap());
    lib.select(b).unwrap();
    let temp = lib
        .add("temporary2", rec.select(0, true).unwrap(), false)
        .unwrap();
    lib.delete(temp).unwrap();
    assert_eq!(lib.current().unwrap().id(), b);
    lib.select(a).unwrap();
    lib.levels(12, 98).unwrap();
    drop(lib);
    let mut lib = Library::open(&dir, PASS).unwrap();
    assert_eq!(lib.search("").count(), 2);
    assert_eq!(lib.devices(), Some(("USB mic", "Phones")));
    let v = lib.current().unwrap();
    assert_eq!(v.id(), a);
    assert_eq!(v.levels(), (12, 98));
    assert_eq!(v.name(), "本地 Private");
    assert!(v.clip().samples()[0] < 0.);
    assert!(lib.delete(b).is_err());
    lib.delete(a).unwrap();
    assert_eq!(lib.current().unwrap().levels(), (65, 85));
    lib.delete(b).unwrap();
    assert!(lib.selected().is_none());
    drop(lib);
    assert!(Library::open(&dir, PASS).unwrap().selected().is_none());
    assert!(root.path().join("synthetic.wav").exists());
}
#[test]
fn local_library_restores_without_prompt_and_preserves_legacy() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("voice");
    let mut rec = source(tmp.path());
    let mut old = Library::open(&dir, PASS).unwrap();
    old.add("示例", rec.select(0, true).unwrap(), true).unwrap();
    old.add("示例 (2)", rec.select(0, true).unwrap(), true)
        .unwrap();
    drop(old);
    let original = fs::read(dir.join("voices.vmv")).unwrap();
    let mut lib = Library::default();
    lib.open_local(&dir).unwrap();
    lib.add("示例", rec.select(0, true).unwrap(), true).unwrap();
    assert_eq!(lib.available_name("示例"), "示例 (2)");
    assert_eq!(
        lib.available_name(" \n "),
        "参考录音"
    );
    assert_eq!(lib.available_name(&"云".repeat(40)).chars().count(), 28);
    assert!(lib.import_legacy(&dir, "wrong-password").is_err());
    lib.import_legacy(&dir, PASS).unwrap();
    lib.import_legacy(&dir, PASS).unwrap();
    assert_eq!(lib.search("").count(), 3);
    lib.rename("新名称").unwrap();
    drop(lib);
    let mut restored = Library::default();
    restored.open_local(&dir).unwrap();
    assert_eq!(restored.current().unwrap().name(), "新名称");
    assert_eq!(fs::read(dir.join("voices.vmv")).unwrap(), original);
    drop(restored);
    fs::remove_file(dir.join("local/library.key")).unwrap();
    assert!(Library::default().open_local(&dir).is_err());
    assert!(!dir.join("local/library.key").exists());
}

#[test]
fn corruption_or_bad_password_never_resets_storage() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("vault");
    let mut rec = source(root.path());
    let mut lib = Library::open(&dir, PASS).unwrap();
    lib.add("voice", rec.select(0, true).unwrap(), true)
        .unwrap();
    drop(lib);
    let path = dir.join("voices.vmv");
    assert!(Library::open(&dir, "incorrect password").is_err());
    let mut bytes = fs::read(&path).unwrap();
    bytes[123] ^= 1;
    fs::write(&path, &bytes).unwrap();
    assert!(Library::open(&dir, PASS).is_err());
    assert_eq!(fs::read(&path).unwrap(), bytes);
    fs::write(path, b"VMVAULT1").unwrap();
    assert!(Library::open(&dir, PASS).is_err());
}
#[test]
fn unlock_does_not_promote_temporary_voices_and_failed_save_rolls_back() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("vault");
    let mut rec = source(root.path());
    let mut lib = Library::default();
    lib.add("memory", rec.select(0, true).unwrap(), false)
        .unwrap();
    lib.unlock(&dir, PASS).unwrap();
    assert!(!lib.current().unwrap().saved());
    lib.add("persist", rec.select(0, true).unwrap(), true)
        .unwrap();
    let path = dir.join("voices.vmv");
    let backup = dir.join("fixture");
    fs::rename(&path, &backup).unwrap();
    fs::create_dir(&path).unwrap();
    assert!(lib.rename("not committed").is_err());
    assert_eq!(lib.current().unwrap().name(), "persist");
    drop(lib);
    fs::remove_dir(&path).unwrap();
    fs::rename(backup, path).unwrap();
    let lib = Library::open(&dir, PASS).unwrap();
    assert_eq!(lib.search("").count(), 1);
    assert_eq!(lib.current().unwrap().name(), "persist");
}
#[test]
fn encrypted_feature_extension_and_invalidation() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("vault");
    let mut rec = source(root.path());
    let entry = || voice_core::FeatureCache {
        binding: [7; 32],
        digest: [8; 32],
        data: vec![55; 799648],
    };
    let mut lib = Library::open(&dir, PASS).unwrap();
    lib.add("temp", rec.select(0, true).unwrap(), false)
        .unwrap();
    assert!(lib.cache_features(entry()).is_err());
    lib.add("saved", rec.select(0, true).unwrap(), true)
        .unwrap();
    lib.cache_features(entry()).unwrap();
    drop(lib);
    let bytes = fs::read(dir.join("voices.vmv")).unwrap();
    assert!(!bytes.windows(32).any(|s| s == [55; 32]));
    let mut lib = Library::open(&dir, PASS).unwrap();
    let f = lib.current().unwrap().features().unwrap();
    assert_eq!(f.data, entry().data);
    assert_eq!(f.binding, [7; 32]);
    lib.replace(rec.select(1000, true).unwrap()).unwrap();
    drop(lib);
    assert!(
        Library::open(&dir, PASS)
            .unwrap()
            .current()
            .unwrap()
            .features()
            .is_none()
    );
}
#[test]
fn silence_and_nonfinite_rejected() {
    let root = tempfile::tempdir().unwrap();
    for (i, sample) in [0., f32::NAN, f32::INFINITY, 1.01].into_iter().enumerate() {
        let path = root.path().join(i.to_string());
        let mut file = hound::WavWriter::create(
            &path,
            hound::WavSpec {
                channels: 1,
                sample_rate: 8000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        for _ in 0..40000 {
            file.write_sample(sample).unwrap();
        }
        file.finalize().unwrap();
        assert!(Recording::open(&path).unwrap().select(0, true).is_err());
    }
}
#[test]
fn bad_wav_and_transient_library() {
    let root = tempfile::tempdir().unwrap();
    let p = root.path().join("short.wav");
    write_output(&p, 8000, &vec![0.1; 39999]).unwrap();
    assert!(Recording::open(&p).unwrap().select(0, true).is_err());
    let mut data = fs::read(&p).unwrap();
    data.pop();
    fs::write(&p, data).unwrap();
    assert!(Recording::open(&p).is_err());
    let mut rec = source(root.path());
    let mut lib = Library::default();
    assert!(
        lib.add("voice", rec.select(0, true).unwrap(), true)
            .is_err()
    );
    assert!(lib.selected().is_none());
    let id = lib
        .add("voice", rec.select(0, true).unwrap(), false)
        .unwrap();
    let stop = lib.begin();
    lib.delete(id).unwrap();
    assert!(stop.cancelled());
    assert_eq!(root.path().read_dir().unwrap().count(), 2);
}
