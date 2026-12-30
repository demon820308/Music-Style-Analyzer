mod process;

use process::ManagedProcess;
use serde::Serialize;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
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
}

pub struct AppState {
    pub backend: Mutex<Option<ManagedProcess>>,
    pub status: Mutex<BackendStatus>,
}

fn find_project_root() -> Option<PathBuf> {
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
        Some(PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .map(PathBuf::from)?),
    ];

    for dir in candidates.into_iter().flatten() {
        if dir.join("src").join("msa").join("api").join("app.py").is_file() {
            return Some(dir);
        }
    }
    None
}

fn find_python(root: &PathBuf) -> PathBuf {
    #[cfg(windows)]
    let venv_py = root.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let venv_py = root.join(".venv").join("bin").join("python");
    if venv_py.is_file() {
        return venv_py;
    }
    #[cfg(windows)]
    {
        PathBuf::from("python.exe")
    }
    #[cfg(not(windows))]
    {
        PathBuf::from("python3")
    }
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

fn spawn_backend_supervisor(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let preferred_addr: SocketAddr = format!("{BACKEND_HOST}:{BACKEND_PORT}").parse().unwrap();
        let state = app.state::<AppState>();

        if is_port_open(&preferred_addr) {
            if wait_for_health(&preferred_addr, Duration::from_secs(3), None, None).is_ok() {
                let mut st = state.status.lock().unwrap();
                st.ready = true;
                st.message = "已连接现有后端服务".to_string();
                st.error = None;
                return;
            }
        }

        let port = match pick_available_port(BACKEND_PORT) {
            Ok(port) => port,
            Err(err) => {
                let mut st = state.status.lock().unwrap();
                st.error = Some(err);
                return;
            }
        };
        let addr: SocketAddr = format!("{BACKEND_HOST}:{port}").parse().unwrap();

        let Some(root) = find_project_root() else {
            let mut st = state.status.lock().unwrap();
            st.error = Some("未找到项目根目录（缺少 src/msa/api/app.py）".to_string());
            return;
        };
        let python = find_python(&root);

        {
            let mut st = state.status.lock().unwrap();
            st.api_base = format!("http://{BACKEND_HOST}:{port}");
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
        .current_dir(&root)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(20)));
        match ManagedProcess::spawn(cmd) {
            Ok(mut proc_handle) => {
                if let Some(stderr) = proc_handle.take_stderr() {
                    let tail = Arc::clone(&stderr_tail);
                    std::thread::spawn(move || {
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            let trimmed = line.trim();
                            if trimmed.is_empty() {
                                continue;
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
        }),
    };

    tauri::Builder::default()
        .manage(app_state)
        .invoke_handler(tauri::generate_handler![get_api_base, get_backend_status])
        .setup(|app| {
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
