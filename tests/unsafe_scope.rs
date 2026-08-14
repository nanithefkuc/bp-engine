use std::fs;
use std::path::Path;

fn inspect(path: &Path, violations: &mut Vec<String>) {
    for entry in fs::read_dir(path).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_dir() {
            inspect(&path, violations);
        } else if path.extension().is_some_and(|extension| extension == "rs")
            && !path.starts_with("src/kernel")
        {
            let source = fs::read_to_string(&path).unwrap();
            let has_unsafe_syntax = source
                .lines()
                .map(str::trim_start)
                .filter(|line| !line.starts_with("//"))
                .any(|line| {
                    ["unsafe {", "unsafe fn", "unsafe impl"]
                        .iter()
                        .any(|needle| line.contains(needle))
                });
            if has_unsafe_syntax {
                violations.push(path.display().to_string());
            }
        }
    }
}

#[test]
fn unsafe_is_confined_to_kernel_owners() {
    let mut violations = Vec::new();
    inspect(Path::new("src"), &mut violations);
    assert!(
        violations.is_empty(),
        "unsafe code outside src/kernel/: {violations:?}"
    );
}
