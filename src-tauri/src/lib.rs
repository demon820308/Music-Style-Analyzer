mod process;
mod runtime;

use process::ManagedProcess;
use runtime::{
    find_bootstrap_host_command, resolve_logs_dir, resolve_runtime_dir, resolve_runtime_target,
    RuntimeTarget,
};
use serde::Serialize;
use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{Manager, State, WindowEvent};

const BACKEND_HOST: &str = "127.0.0.1";
const BACKEND_PORT: u16 = 18766;

#[derive(Debug, Clone, Serialize)]
pub struct BackendStatus {
    pub ready: bool,
    pub api_base: String,
    pub message: String,
    pub error: Option<String>,
    pub needs_bootstrap: bool,
    pub bootstrapping: bool,
}

pub struct AppState {
    pub backend: Mutex<Option<ManagedProcess>>,
    pub status: Mutex<BackendStatus>,
    pub resources_dir: Mutex<Option<PathBuf>>,
}

fn is_port_open(addr: &SocketAddr) -> bool {
    TcpStream::connect_timeout(addr, Duration::from_millis(250)).is_ok()
}

// shortcut: brief TOCTOU window between releasing the probe listener and uvicorn binding
fn pick_available_port(preferred: u16) -> Result<u16, String> {
    if TcpListener::bind((BACKEND_HOST, preferred)).is_ok() {
        return Ok(preferred);
    }
    let listener = TcpListener::bind((BACKEND_HOST, 0))
        .map_err(|e| format!("无法分配可用端口: {e}"))?;
    listener
        .local_addr()
        .map(|addr| addr.port())
        .map_err(|e| format!("读取已分配端口失败: {e}"))
}

fn wait_for_health(
    addr: &SocketAddr,
    timeout: Duration,
    backend: Option<&Mutex<Option<ManagedProcess>>>,
    stderr_tail: Option<&Arc<Mutex<VecDeque<String>>>>,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(backend_mutex) = backend {
            let exited = backend_mutex
                .lock()
                .unwrap()
                .as_mut()
                .map(|p| !p.is_running())
                .unwrap_or(false);
            if exited {
                std::thread::sleep(Duration::from_millis(50));
                let detail = stderr_tail
                    .map(|buf| {
                        let lines = buf.lock().unwrap();
                        let start = lines.len().saturating_sub(3);
                        lines.iter().skip(start).cloned().collect::<Vec<_>>().join(" | ")
                    })
                    .unwrap_or_default();
                return Err(if detail.is_empty() {
                    "后端进程提前退出（无错误输出）".to_string()
                } else {
                    format!("后端进程提前退出: {detail}")
                });
            }
        }
        if let Ok(mut stream) = TcpStream::connect_timeout(addr, Duration::from_millis(400)) {
            use std::io::{Read, Write};
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let req = format!(
                "GET /api/v1/health HTTP/1.1\r\nHost: {BACKEND_HOST}:{}\r\nConnection: close\r\n\r\n",
                addr.port()
            );
            if stream.write_all(req.as_bytes()).is_ok() {
                let mut buf = [0u8; 64];
                if let Ok(n) = stream.read(&mut buf) {
                    let head = String::from_utf8_lossy(&buf[..n]);
                    if head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200") {
                        return Ok(());
                    }
                    if backend.is_none() && head.starts_with("HTTP/") {
                        return Err("端口已被其他服务占用".to_string());
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    Err("后端服务启动超时（/api/v1/health 未就绪）".to_string())
}

#[tauri::command]
fn get_api_base(state: State<'_, AppState>) -> String {
    state.status.lock().unwrap().api_base.clone()
}

#[tauri::command]
fn get_backend_status(state: State<'_, AppState>) -> BackendStatus {
    state.status.lock().unwrap().clone()
}

#[tauri::command]
fn get_logs_dir() -> String {
    resolve_logs_dir().to_string_lossy().into_owned()
}

#[tauri::command]
fn start_runtime_bootstrap(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    tier: Option<String>,
    cn_mirror: Option<bool>,
) -> Result<(), String> {
    let tier_val = tier.unwrap_or_else(|| "core".to_string());
    if tier_val != "core" && tier_val != "full" {
        return Err("无效的运行环境档位（仅支持 core 或 full）".to_string());
    }
    let use_cn = cn_mirror.unwrap_or(true);

    let (resources_dir, runtime_dir) = {
        let bundled = state.resources_dir.lock().unwrap().clone();
        match resolve_runtime_target(bundled) {
            RuntimeTarget::NeedsBootstrap {
                resources_dir,
                runtime_dir,
            } => (resources_dir, runtime_dir),
            RuntimeTarget::Dev { .. } | RuntimeTarget::InstalledReady { .. } => {
                spawn_backend_supervisor(app);
                return Ok(());
            }
            RuntimeTarget::MissingResources(msg) => return Err(msg),
        }
    };

    {
        let mut st = state.status.lock().unwrap();
        if st.bootstrapping {
            return Ok(());
        }
        st.bootstrapping = true;
        st.needs_bootstrap = true;
        st.error = None;
        st.message = "正在准备初始化本地 Python 分析环境...".to_string();
    }

    let script = resources_dir.join("scripts").join("bootstrap_runtime.py");
    let app_version = app.package_info().version.to_string();

    std::thread::spawn(move || {
        let fail = |msg: String| {
            let st_ref = app.state::<AppState>();
            let mut st = st_ref.status.lock().unwrap();
            st.bootstrapping = false;
            st.needs_bootstrap = true;
            st.error = Some(msg);
        };

        if !script.is_file() {
            fail(format!("未找到环境初始化脚本: {}", script.display()));
            return;
        }

        let Some((bin, mut args)) = find_bootstrap_host_command() else {
            fail("未检测到可用的 Python 3.11 或 uv，请先安装 Python 3.11 或 uv 后重试".to_string());
            return;
        };

        args.push(script.to_string_lossy().into_owned());
        args.push("--resources-dir".to_string());
        args.push(resources_dir.to_string_lossy().into_owned());
        args.push("--runtime-dir".to_string());
        args.push(runtime_dir.to_string_lossy().into_owned());
        args.push("--app-version".to_string());
        args.push(app_version);
        args.push("--tier".to_string());
        args.push(tier_val);
        if use_cn {
            args.push("--cn-mirror".to_string());
        }

        let mut cmd = Command::new(&bin);
        cmd.args(&args)
            .env("PYTHONUTF8", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let logs_dir = resolve_logs_dir();
        let log_path = logs_dir.join("tauri-bootstrap.log");
        let log_file = std::fs::create_dir_all(&logs_dir).ok().and_then(|_| {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log_path)
                .ok()
        });
        let shared_log = Arc::new(Mutex::new(log_file));

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                fail(format!("启动初始化进程失败: {e}"));
                return;
            }
        };

        let mut readers = Vec::new();
        if let Some(stdout) = child.stdout.take() {
            let app_clone = app.clone();
            let log_clone = Arc::clone(&shared_log);
            readers.push(std::thread::spawn(move || {
                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(mut guard) = log_clone.lock() {
                        if let Some(file) = guard.as_mut() {
                            let _ = writeln!(file, "[stdout] {trimmed}");
                        }
                    }
                    let st_ref = app_clone.state::<AppState>();
                    let mut st = st_ref.status.lock().unwrap();
                    st.message = trimmed.to_string();
                }
            }));
        }

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(10)));
        if let Some(stderr) = child.stderr.take() {
            let log_clone = Arc::clone(&shared_log);
            let tail_clone = Arc::clone(&stderr_tail);
            readers.push(std::thread::spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(mut guard) = log_clone.lock() {
                        if let Some(file) = guard.as_mut() {
                            let _ = writeln!(file, "[stderr] {trimmed}");
                        }
                    }
                    let mut buf = tail_clone.lock().unwrap();
                    if buf.len() == 10 {
                        buf.pop_front();
                    }
                    buf.push_back(trimmed.to_string());
                }
            }));
        }

        let status = child.wait();
        for handle in readers {
            let _ = handle.join();
        }

        match status {
            Ok(s) if s.success() => {
                {
                    let st_ref = app.state::<AppState>();
                    let mut st = st_ref.status.lock().unwrap();
                    st.bootstrapping = false;
                    st.needs_bootstrap = false;
                    st.error = None;
                    st.message = "运行环境初始化完成，正在启动后端...".to_string();
                }
                spawn_backend_supervisor(app);
            }
            Ok(s) => {
                let tail = stderr_tail
                    .lock()
                    .unwrap()
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ");
                let detail = if tail.is_empty() {
                    format!("初始化失败（退出码 {:?}），请查看日志 {}", s.code(), log_path.display())
                } else {
                    format!("初始化失败：{tail}（日志：{}）", log_path.display())
                };
                fail(detail);
            }
            Err(e) => fail(format!("等待初始化进程失败: {e}")),
        }
    });

    Ok(())
}

fn spawn_backend_supervisor(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let preferred_addr: SocketAddr = format!("{BACKEND_HOST}:{BACKEND_PORT}").parse().unwrap();
        let state = app.state::<AppState>();

        if is_port_open(&preferred_addr) {
            if wait_for_health(&preferred_addr, Duration::from_secs(3), None, None).is_ok() {
                let mut st = state.status.lock().unwrap();
                st.ready = true;
                st.needs_bootstrap = false;
                st.bootstrapping = false;
                st.message = "已连接现有后端服务".to_string();
                st.error = None;
                return;
            }
        }

        let bundled = state.resources_dir.lock().unwrap().clone();
        let (python, cwd, resources_dir, add_pythonpath) = match resolve_runtime_target(bundled) {
            RuntimeTarget::Dev { root, python } => (python, root.clone(), root, false),
            RuntimeTarget::InstalledReady {
                resources_dir,
                python,
            } => (python, resolve_runtime_dir(), resources_dir, true),
            RuntimeTarget::NeedsBootstrap { .. } => {
                let mut st = state.status.lock().unwrap();
                st.ready = false;
                st.needs_bootstrap = true;
                st.bootstrapping = false;
                st.error = None;
                st.message = "首次运行需要初始化本地 Python 分析环境".to_string();
                return;
            }
            RuntimeTarget::MissingResources(msg) => {
                let mut st = state.status.lock().unwrap();
                st.error = Some(msg);
                return;
            }
        };

        let port = match pick_available_port(BACKEND_PORT) {
            Ok(port) => port,
            Err(err) => {
                let mut st = state.status.lock().unwrap();
                st.error = Some(err);
                return;
            }
        };
        let addr: SocketAddr = format!("{BACKEND_HOST}:{port}").parse().unwrap();

        {
            let mut st = state.status.lock().unwrap();
            st.api_base = format!("http://{BACKEND_HOST}:{port}");
            st.needs_bootstrap = false;
            st.message = "正在启动 Python 分析后端...".to_string();
        }

        let mut cmd = Command::new(&python);
        cmd.args([
            "-m",
            "uvicorn",
            "msa.api.app:app",
            "--host",
            BACKEND_HOST,
            "--port",
            &port.to_string(),
            "--no-use-colors",
        ])
        .current_dir(&cwd)
        .env("MSA_RESOURCES_DIR", &resources_dir)
        .env("PYTHONUTF8", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        if add_pythonpath {
            cmd.env("PYTHONPATH", resources_dir.join("src"));
        }

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(20)));
        match ManagedProcess::spawn(cmd) {
            Ok(mut proc_handle) => {
                if let Some(stderr) = proc_handle.take_stderr() {
                    let tail = Arc::clone(&stderr_tail);
                    let logs_dir = resolve_logs_dir();
                    std::thread::spawn(move || {
                        let mut log_file = std::fs::create_dir_all(&logs_dir).ok().and_then(|_| {
                            OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(logs_dir.join("tauri-backend.log"))
                                .ok()
                        });
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            let trimmed = line.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            if let Some(file) = log_file.as_mut() {
                                let _ = writeln!(file, "{trimmed}");
                            }
                            let mut buf = tail.lock().unwrap();
                            if buf.len() == 20 {
                                buf.pop_front();
                            }
                            buf.push_back(trimmed.to_string());
                        }
                    });
                }
                *state.backend.lock().unwrap() = Some(proc_handle);
            }
            Err(err) => {
                let mut st = state.status.lock().unwrap();
                st.error = Some(err);
                return;
            }
        }

        match wait_for_health(
            &addr,
            Duration::from_secs(45),
            Some(&state.backend),
            Some(&stderr_tail),
        ) {
            Ok(()) => {
                let mut st = state.status.lock().unwrap();
                st.ready = true;
                st.message = "后端服务已就绪".to_string();
                st.error = None;
            }
            Err(err) => {
                let mut st = state.status.lock().unwrap();
                st.error = Some(err);
            }
        }
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let api_base = format!("http://{BACKEND_HOST}:{BACKEND_PORT}");
    let app_state = AppState {
        backend: Mutex::new(None),
        status: Mutex::new(BackendStatus {
            ready: false,
            api_base,
            message: "正在初始化...".to_string(),
            error: None,
            needs_bootstrap: false,
            bootstrapping: false,
        }),
        resources_dir: Mutex::new(None),
    };

    tauri::Builder::default()
        .manage(app_state)
        .invoke_handler(tauri::generate_handler![
            get_api_base,
            get_backend_status,
            get_logs_dir,
            start_runtime_bootstrap
        ])
        .setup(|app| {
            let res_dir = app.path().resource_dir().ok();
            *app.state::<AppState>().resources_dir.lock().unwrap() = res_dir;
            spawn_backend_supervisor(app.handle().clone());
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::Destroyed = event {
                let state = window.state::<AppState>();
                let mut backend = state.backend.lock().unwrap();
                if let Some(mut proc_handle) = backend.take() {
                    proc_handle.terminate();
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running Music Style Analyzer");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_available_port_falls_back_when_occupied() {
        let occupied = TcpListener::bind((BACKEND_HOST, 0)).expect("bind occupied listener");
        let occupied_port = occupied.local_addr().unwrap().port();
        let chosen = pick_available_port(occupied_port).expect("pick fallback port");
        assert_ne!(chosen, 0);
        assert_ne!(chosen, occupied_port);
    }
}
