use std::path::{Path, PathBuf};

pub const APP_NAME: &str = "MusicStyleAnalyzer";
pub const READY_MARKER: &str = "runtime-ready.json";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeTarget {
    Dev {
        root: PathBuf,
        python: PathBuf,
    },
    InstalledReady {
        resources_dir: PathBuf,
        python: PathBuf,
    },
    NeedsBootstrap {
        resources_dir: PathBuf,
        runtime_dir: PathBuf,
    },
    MissingResources(String),
}

pub fn resolve_app_base_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join(APP_NAME);
            }
        }
        return std::env::temp_dir().join(APP_NAME);
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join(APP_NAME);
            }
        }
        return std::env::temp_dir().join(APP_NAME);
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join(APP_NAME);
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join(APP_NAME);
            }
        }
        return std::env::temp_dir().join(APP_NAME);
    }
}

pub fn resolve_logs_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Logs")
                    .join(APP_NAME);
            }
        }
        return std::env::temp_dir().join(format!("{APP_NAME}-logs"));
    }
    #[cfg(not(target_os = "macos"))]
    {
        resolve_app_base_dir().join("logs")
    }
}

pub fn resolve_runtime_dir() -> PathBuf {
    resolve_app_base_dir().join("runtime")
}

pub fn venv_python_path(runtime_dir: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        runtime_dir.join("venv").join("Scripts").join("python.exe")
    }
    #[cfg(not(windows))]
    {
        runtime_dir.join("venv").join("bin").join("python")
    }
}

pub fn has_bundled_resources(dir: &Path) -> bool {
    dir.join("config").join("runtime.yaml").is_file()
        && dir.join("src").join("msa").join("api").join("app.py").is_file()
}

pub fn find_dev_root() -> Option<PathBuf> {
    let candidates = [
        std::env::current_dir().ok(),
        std::env::current_dir()
            .ok()
            .and_then(|p| p.parent().map(PathBuf::from)),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(PathBuf::from)),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.ancestors().nth(3).map(PathBuf::from)),
        Some(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .map(PathBuf::from)?,
        ),
    ];

    for dir in candidates.into_iter().flatten() {
        let app_py = dir.join("src").join("msa").join("api").join("app.py");
        let venv_py = dev_venv_python(&dir);
        if app_py.is_file() && venv_py.is_file() {
            return Some(dir);
        }
    }
    None
}

pub fn dev_venv_python(root: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        root.join(".venv").join("Scripts").join("python.exe")
    }
    #[cfg(not(windows))]
    {
        root.join(".venv").join("bin").join("python")
    }
}

pub fn resolve_runtime_target_with(
    dev_root: Option<PathBuf>,
    bundled_resource_dir: Option<PathBuf>,
    runtime_dir: PathBuf,
) -> RuntimeTarget {
    if let Some(root) = dev_root {
        let python = dev_venv_python(&root);
        if python.is_file() {
            return RuntimeTarget::Dev { root, python };
        }
    }

    if let Some(res_dir) = bundled_resource_dir {
        if has_bundled_resources(&res_dir) {
            let py = venv_python_path(&runtime_dir);
            let marker = runtime_dir.join(READY_MARKER);
            if py.is_file() && marker.is_file() {
                return RuntimeTarget::InstalledReady {
                    resources_dir: res_dir,
                    python: py,
                };
            }
            return RuntimeTarget::NeedsBootstrap {
                resources_dir: res_dir,
                runtime_dir,
            };
        }
    }

    RuntimeTarget::MissingResources(
        "未找到可用的分析后端资源（缺少 src/msa/api/app.py 或 config/runtime.yaml）".to_string(),
    )
}

pub fn resolve_runtime_target(bundled_resource_dir: Option<PathBuf>) -> RuntimeTarget {
    resolve_runtime_target_with(find_dev_root(), bundled_resource_dir, resolve_runtime_dir())
}

/// Find a host Python or uv command capable of running scripts/bootstrap_runtime.py.
pub fn find_bootstrap_host_command() -> Option<(String, Vec<String>)> {
    let candidates: &[(&str, &[&str])] = if cfg!(windows) {
        &[
            ("py", &["-3.11"]),
            ("python", &[]),
            ("python3", &[]),
            ("uv", &["run", "--no-project", "--python", "3.11", "python"]),
        ]
    } else {
        &[
            ("python3.11", &[]),
            ("python3", &[]),
            ("uv", &["run", "--no-project", "--python", "3.11", "python"]),
        ]
    };

    for (bin, args) in candidates {
        let check = std::process::Command::new(bin)
            .args(["--version"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        if check.map(|s| s.success()).unwrap_or(false) {
            return Some((
                (*bin).to_string(),
                args.iter().map(|s| (*s).to_string()).collect(),
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("msa_rt_test_{label}_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn seed_resources(res: &Path) {
        fs::create_dir_all(res.join("config")).unwrap();
        fs::write(res.join("config").join("runtime.yaml"), "runtime: {}\n").unwrap();
        fs::create_dir_all(res.join("src").join("msa").join("api")).unwrap();
        fs::write(
            res.join("src").join("msa").join("api").join("app.py"),
            "app = None\n",
        )
        .unwrap();
    }

    #[test]
    fn installed_without_venv_needs_bootstrap() {
        let base = make_temp_dir("needs");
        let res = base.join("res");
        let rt = base.join("runtime");
        seed_resources(&res);

        let target = resolve_runtime_target_with(None, Some(res.clone()), rt.clone());
        assert_eq!(
            target,
            RuntimeTarget::NeedsBootstrap {
                resources_dir: res,
                runtime_dir: rt,
            }
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn installed_with_venv_and_marker_is_ready() {
        let base = make_temp_dir("ready");
        let res = base.join("res");
        let rt = base.join("runtime");
        seed_resources(&res);

        let py = venv_python_path(&rt);
        fs::create_dir_all(py.parent().unwrap()).unwrap();
        fs::write(&py, "").unwrap();
        fs::write(rt.join(READY_MARKER), "{}").unwrap();

        let target = resolve_runtime_target_with(None, Some(res.clone()), rt);
        assert_eq!(
            target,
            RuntimeTarget::InstalledReady {
                resources_dir: res,
                python: py,
            }
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn missing_resources_reports_error() {
        let base = make_temp_dir("missing");
        let target = resolve_runtime_target_with(None, Some(base.join("empty")), base.join("rt"));
        assert!(matches!(target, RuntimeTarget::MissingResources(_)));
        let _ = fs::remove_dir_all(&base);
    }
}
