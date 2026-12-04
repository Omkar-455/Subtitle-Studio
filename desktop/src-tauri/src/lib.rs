use rand::{distributions::Alphanumeric, Rng};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{Manager, RunEvent};
use tauri_plugin_dialog::DialogExt;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Deserialize)]
struct ReadyFilePayload {
    base_url: String,
    port: u16,
}

struct BackendRuntime {
    port: u16,
    base_url: String,
    status: String, // "not_started" | "starting" | "ready" | "crashed" | "stopped"
    sidecar_mode: String,
    sidecar_path: Option<String>,
    log_path: Option<String>,
    ready_file_path: Option<PathBuf>,
    exit_code: Option<i32>,
    last_error: Option<String>,
    generation: u64,
    child: Option<Child>,
}

struct BackendState {
    token: String,
    runtime: Arc<Mutex<BackendRuntime>>,
    shutting_down: Arc<AtomicBool>,
}

#[derive(Serialize)]
struct BackendConnectionInfo {
    base_url: String,
    token: String,
    port: u16,
    desktop_mode: bool,
    status: String,
    sidecar_mode: String,
    sidecar_path: Option<String>,
    log_path: Option<String>,
    exit_code: Option<i32>,
    last_error: Option<String>,
    os: String,
    arch: String,
}

#[derive(Serialize)]
struct DesktopInfo {
    version: String,
    os: String,
    arch: String,
    sidecar_mode: String,
    base_url: String,
    status: String,
    log_path: Option<String>,
}

fn generate_session_token() -> String {
    rand::thread_rng()
        .sample_iter(&Alphanumeric)
        .take(40)
        .map(char::from)
        .collect()
}

fn backend_exe_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "subtitle-studio-backend.exe"
    } else {
        "subtitle-studio-backend"
    }
}

fn resolve_desktop_logs_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let dir = PathBuf::from(local)
                .join("Subtitle Studio")
                .join("storage")
                .join("logs");
            let _ = fs::create_dir_all(&dir);
            return dir;
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let dir = PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Subtitle Studio")
                .join("storage")
                .join("logs");
            let _ = fs::create_dir_all(&dir);
            return dir;
        }
    }
    let fallback = std::env::temp_dir().join("subtitle-studio-logs");
    let _ = fs::create_dir_all(&fallback);
    fallback
}

fn read_log_tail(log_path: Option<&str>, max_lines: usize) -> String {
    let Some(p) = log_path else {
        return String::new();
    };
    let Ok(bytes) = fs::read(p) else {
        return String::new();
    };
    // Strip NUL bytes (from UTF-16 chunks) and ANSI CSI color codes from native C++ runtimes
    let filtered: Vec<u8> = bytes.into_iter().filter(|&b| b != 0).collect();
    let text = String::from_utf8_lossy(&filtered);
    let mut cleaned = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                while let Some(&nc) = chars.peek() {
                    chars.next();
                    if nc.is_ascii_alphabetic() {
                        break;
                    }
                }
                continue;
            }
        }
        cleaned.push(c);
    }
    let lines: Vec<&str> = cleaned.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() {
        return String::new();
    }
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join(" | ")
}

fn open_sidecar_log_files(log_file: &Path) -> (Stdio, Stdio) {
    match OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(log_file)
    {
        Ok(file) => match file.try_clone() {
            Ok(err_file) => (Stdio::from(file), Stdio::from(err_file)),
            Err(_) => (Stdio::from(file), Stdio::null()),
        },
        Err(_) => (Stdio::null(), Stdio::null()),
    }
}

fn resolve_sidecar_paths(app: &tauri::AppHandle) -> (Option<PathBuf>, Option<PathBuf>, String) {
    let exe_name = backend_exe_name();
    let mut candidate_dirs: Vec<PathBuf> = Vec::new();

    if let Ok(res_dir) = app.path().resource_dir() {
        candidate_dirs.push(res_dir.join("backend"));
        candidate_dirs.push(res_dir.join("resources").join("backend"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidate_dirs.push(parent.join("backend"));
            candidate_dirs.push(parent.join("resources").join("backend"));
            if let Some(mac_contents) = parent.parent() {
                candidate_dirs.push(mac_contents.join("Resources").join("backend"));
            }
        }
    }

    for dir in candidate_dirs {
        let exe_path = dir.join(exe_name);
        if exe_path.is_file() {
            return (Some(exe_path), Some(dir), "bundled_sidecar".to_string());
        }
    }

    // Development fallback (`tauri dev` / debug builds): workspace .venv Python server_entry.py
    #[cfg(debug_assertions)]
    {
        if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
            let repo_root = Path::new(manifest_dir)
                .parent()
                .and_then(|p| p.parent())
                .map(PathBuf::from);
            if let Some(root) = repo_root {
                let dev_py = if cfg!(target_os = "windows") {
                    root.join(".venv").join("Scripts").join("python.exe")
                } else {
                    root.join(".venv").join("bin").join("python")
                };
                let entry = root.join("packaging").join("server_entry.py");
                if dev_py.is_file() && entry.is_file() {
                    return (Some(dev_py), Some(root), "dev_python_venv".to_string());
                }
            }
        }
    }

    (None, None, "unavailable".to_string())
}

fn try_read_ready_file(ready_path: Option<&PathBuf>) -> Option<(u16, String)> {
    let path = ready_path?;
    let raw = fs::read_to_string(path).ok()?;
    let parsed: ReadyFilePayload = serde_json::from_str(&raw).ok()?;
    if parsed.port > 0 && parsed.base_url.starts_with("http://127.0.0.1:") {
        Some((parsed.port, parsed.base_url))
    } else {
        None
    }
}

fn probe_loopback_health(port: u16, token: &str) -> bool {
    if port == 0 {
        return false;
    }
    let addr_str = format!("127.0.0.1:{}", port);
    let Ok(addr) = addr_str.parse::<SocketAddr>() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: {}\r\nX-Subtitle-Studio-Token: {}\r\nConnection: close\r\n\r\n",
        addr_str, token
    );
    if stream.write_all(req.as_bytes()).is_err() || stream.flush().is_err() {
        return false;
    }
    let mut buf = String::new();
    let _ = stream.read_to_string(&mut buf);
    (buf.starts_with("HTTP/1.1 200") || buf.starts_with("HTTP/1.0 200")) && buf.contains("\"status\"")
}

fn post_loopback_shutdown(port: u16, token: &str) {
    if port == 0 {
        return;
    }
    let addr_str = format!("127.0.0.1:{}", port);
    if let Ok(addr) = addr_str.parse::<SocketAddr>() {
        if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(600)) {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(900)));
            let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
            let req = format!(
                "POST /api/shutdown HTTP/1.1\r\nHost: {}\r\nX-Subtitle-Studio-Token: {}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
                addr_str, token
            );
            let _ = stream.write_all(req.as_bytes());
            let _ = stream.flush();
            let mut buf = [0u8; 256];
            let _ = stream.read(&mut buf);
        }
    }
}

fn refresh_runtime_status_locked(rt: &mut BackendRuntime, token: &str) {
    let mut exited_code: Option<Option<i32>> = None;
    if let Some(child) = rt.child.as_mut() {
        match child.try_wait() {
            Ok(Some(status)) => exited_code = Some(status.code()),
            Ok(None) => {}
            Err(err) => {
                rt.status = "crashed".to_string();
                rt.last_error = Some(format!("Failed querying backend process status: {}", err));
                return;
            }
        }
    }
    if let Some(code) = exited_code {
        rt.child = None;
        if rt.status != "stopped" {
            rt.status = "crashed".to_string();
            rt.exit_code = code;
            let tail = read_log_tail(rt.log_path.as_deref(), 8);
            rt.last_error = Some(if tail.is_empty() {
                format!("Backend process stopped unexpectedly (exit code {:?}).", code)
            } else {
                format!("Backend process exited (code {:?}): {}", code, tail)
            });
        }
        return;
    }

    if rt.port == 0 {
        if let Some((bound_port, bound_url)) = try_read_ready_file(rt.ready_file_path.as_ref()) {
            rt.port = bound_port;
            rt.base_url = bound_url;
        }
    }

    if rt.status == "starting" && rt.child.is_some() && rt.port > 0 && probe_loopback_health(rt.port, token) {
        rt.status = "ready".to_string();
        rt.last_error = None;
    }
}

fn spawn_backend_monitor(
    runtime: Arc<Mutex<BackendRuntime>>,
    token: String,
    shutting_down: Arc<AtomicBool>,
    expected_gen: u64,
) {
    std::thread::spawn(move || {
        while !shutting_down.load(Ordering::Relaxed) {
            let (bound_port, current_status, ready_path) = {
                let Ok(mut rt) = runtime.lock() else {
                    break;
                };
                if rt.generation != expected_gen {
                    break;
                }
                if matches!(rt.status.as_str(), "not_started" | "crashed" | "stopped") {
                    break;
                }
                if let Some(child) = rt.child.as_mut() {
                    if let Ok(Some(exit)) = child.try_wait() {
                        rt.child = None;
                        rt.status = "crashed".to_string();
                        rt.exit_code = exit.code();
                        let tail = read_log_tail(rt.log_path.as_deref(), 8);
                        rt.last_error = Some(if tail.is_empty() {
                            format!("Backend process exited (code {:?}).", exit.code())
                        } else {
                            format!("Backend process exited (code {:?}): {}", exit.code(), tail)
                        });
                        break;
                    }
                }
                (rt.port, rt.status.clone(), rt.ready_file_path.clone())
            };

            let mut eff_port = bound_port;
            let mut eff_url: Option<String> = None;
            if eff_port == 0 {
                if let Some((p, u)) = try_read_ready_file(ready_path.as_ref()) {
                    eff_port = p;
                    eff_url = Some(u);
                }
            }

            if eff_port > 0 && current_status == "starting" && probe_loopback_health(eff_port, &token) {
                if let Ok(mut rt) = runtime.lock() {
                    if rt.generation == expected_gen {
                        if let Some(u) = eff_url {
                            rt.port = eff_port;
                            rt.base_url = u;
                        }
                        if rt.status == "starting" {
                            rt.status = "ready".to_string();
                            rt.last_error = None;
                        }
                    }
                }
            } else if eff_url.is_some() {
                if let Ok(mut rt) = runtime.lock() {
                    if rt.generation == expected_gen && rt.port == 0 {
                        if let Some(u) = eff_url {
                            rt.port = eff_port;
                            rt.base_url = u;
                        }
                    }
                }
            }

            let sleep_ms = if current_status == "starting" { 250 } else { 2000 };
            std::thread::sleep(Duration::from_millis(sleep_ms));
        }
    });
}

fn spawn_backend_sidecar(app: &tauri::AppHandle, state: &BackendState) -> Result<(), String> {
    let (program_opt, work_dir_opt, mode) = resolve_sidecar_paths(app);
    let logs_dir = resolve_desktop_logs_dir();
    let log_file_path = logs_dir.join("backend-sidecar.log");
    let log_str = log_file_path.to_string_lossy().to_string();

    let program = match program_opt {
        Some(p) => p,
        None => {
            let msg = "Bundled backend executable (backend/subtitle-studio-backend) was not found inside the application directory.".to_string();
            let _ = fs::write(&log_file_path, &msg);
            if let Ok(mut rt) = state.runtime.lock() {
                rt.status = "not_started".to_string();
                rt.sidecar_mode = mode;
                rt.sidecar_path = None;
                rt.log_path = Some(log_str);
                rt.last_error = Some(msg.clone());
            }
            return Err(msg);
        }
    };

    let work_dir = work_dir_opt.unwrap_or_else(|| {
        program
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
    });

    let next_gen = {
        let mut rt = state.runtime.lock().map_err(|_| "Backend state lock poisoned".to_string())?;
        rt.generation = rt.generation.wrapping_add(1);
        rt.port = 0;
        rt.base_url = String::new();
        rt.status = "starting".to_string();
        rt.sidecar_mode = mode.clone();
        rt.sidecar_path = Some(program.to_string_lossy().to_string());
        rt.log_path = Some(log_str);
        rt.exit_code = None;
        rt.last_error = None;
        let ready_file = logs_dir.join(format!("backend-ready-{}-{}.json", std::process::id(), rt.generation));
        let _ = fs::remove_file(&ready_file);
        rt.ready_file_path = Some(ready_file.clone());
        (rt.generation, ready_file)
    };
    let (gen_id, ready_file) = next_gen;

    // Validate PyInstaller _internal directory before launching bundled sidecar
    if mode == "bundled_sidecar" {
        let internal_dir = work_dir.join("_internal");
        if !internal_dir.is_dir() {
            let msg = format!(
                "Packaged backend runtime directory is incomplete: missing '_internal' folder inside {:?}. Reinstall the application.",
                work_dir
            );
            let _ = fs::write(&log_file_path, &msg);
            if let Ok(mut rt) = state.runtime.lock() {
                rt.status = "crashed".to_string();
                rt.last_error = Some(msg.clone());
            }
            return Err(msg);
        }
    }

    let (stdout_cfg, stderr_cfg) = open_sidecar_log_files(&log_file_path);
    let mut cmd = Command::new(&program);
    if mode == "dev_python_venv" {
        cmd.arg(work_dir.join("packaging").join("server_entry.py"));
    }
    let pid_str = std::process::id().to_string();
    cmd.arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg("0")
        .arg("--parent-pid")
        .arg(&pid_str)
        .arg("--ready-file")
        .arg(&ready_file)
        .current_dir(&work_dir)
        .env("SUBTITLE_STUDIO_DESKTOP", "1")
        .env("SUBTITLE_STUDIO_AUTH_TOKEN", &state.token)
        .env("SUBTITLE_STUDIO_ALLOW_EXIT", "1")
        .env("SUBTITLE_STUDIO_PARENT_PID", &pid_str)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(stdout_cfg)
        .stderr(stderr_cfg);

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("Failed to start backend process {:?}: {}", program, e);
            let _ = File::create(&log_file_path).and_then(|mut f| writeln!(f, "{}", msg));
            if let Ok(mut rt) = state.runtime.lock() {
                rt.status = "not_started".to_string();
                rt.last_error = Some(msg.clone());
            }
            return Err(msg);
        }
    };

    if let Ok(mut rt) = state.runtime.lock() {
        rt.child = Some(child);
    }

    spawn_backend_monitor(
        Arc::clone(&state.runtime),
        state.token.clone(),
        Arc::clone(&state.shutting_down),
        gen_id,
    );
    Ok(())
}

fn shutdown_sidecar(state: &BackendState) {
    let (port, maybe_child, ready_path) = {
        let Ok(mut rt) = state.runtime.lock() else {
            return;
        };
        rt.generation = rt.generation.wrapping_add(1);
        rt.status = "stopped".to_string();
        (rt.port, rt.child.take(), rt.ready_file_path.take())
    };

    if let Some(rp) = ready_path {
        let _ = fs::remove_file(rp);
    }
    if maybe_child.is_some() {
        post_loopback_shutdown(port, &state.token);
    }
    if let Some(mut child) = maybe_child {
        let deadline = Instant::now() + Duration::from_millis(2500);
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
            }
        }
    }
}

fn snapshot_connection_info(state: &BackendState) -> BackendConnectionInfo {
    let Ok(mut rt) = state.runtime.lock() else {
        return BackendConnectionInfo {
            base_url: String::new(),
            token: String::new(),
            port: 0,
            desktop_mode: true,
            status: "crashed".to_string(),
            sidecar_mode: "unknown".to_string(),
            sidecar_path: None,
            log_path: None,
            exit_code: None,
            last_error: Some("Internal backend state lock failed.".to_string()),
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
        };
    };
    refresh_runtime_status_locked(&mut rt, &state.token);
    BackendConnectionInfo {
        base_url: rt.base_url.clone(),
        token: state.token.clone(),
        port: rt.port,
        desktop_mode: true,
        status: rt.status.clone(),
        sidecar_mode: rt.sidecar_mode.clone(),
        sidecar_path: rt.sidecar_path.clone(),
        log_path: rt.log_path.clone(),
        exit_code: rt.exit_code,
        last_error: rt.last_error.clone(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    }
}

#[tauri::command]
fn get_backend_connection(state: tauri::State<BackendState>) -> BackendConnectionInfo {
    snapshot_connection_info(&state)
}

#[tauri::command]
fn restart_backend(app: tauri::AppHandle, state: tauri::State<BackendState>) -> BackendConnectionInfo {
    shutdown_sidecar(&state);
    let _ = spawn_backend_sidecar(&app, &state);
    snapshot_connection_info(&state)
}

#[tauri::command]
fn stop_backend(state: tauri::State<BackendState>) -> BackendConnectionInfo {
    shutdown_sidecar(&state);
    snapshot_connection_info(&state)
}

#[tauri::command]
fn get_desktop_info(state: tauri::State<BackendState>) -> DesktopInfo {
    let info = snapshot_connection_info(&state);
    DesktopInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        os: info.os,
        arch: info.arch,
        sidecar_mode: info.sidecar_mode,
        base_url: info.base_url,
        status: info.status,
        log_path: info.log_path,
    }
}

#[tauri::command]
async fn pick_model_folder(app: tauri::AppHandle) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let picked = app.dialog().file().blocking_pick_folder();
        Ok(picked.map(|fp| fp.to_string()))
    })
    .await
    .map_err(|e| format!("Dialog task failed: {}", e))?
}

fn sanitize_export_filename(filename: &str) -> String {
    let raw_name = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("subtitles.srt")
        .trim();
    let clean_name: String = raw_name
        .chars()
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    if clean_name.is_empty() {
        "subtitles.srt".to_string()
    } else {
        clean_name
    }
}

fn write_export_bytes(dest_path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = dest_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create destination folder: {}", e))?;
        }
    }
    std::fs::write(dest_path, bytes)
        .map_err(|e| format!("Failed to write export file '{}': {}", dest_path.display(), e))
}

#[tauri::command]
async fn save_export_file(
    window: tauri::Window,
    app: tauri::AppHandle,
    filename: String,
    bytes: Vec<u8>,
) -> Result<Option<String>, String> {
    let clean_name = sanitize_export_filename(&filename);
    let mut builder = app
        .dialog()
        .file()
        .set_parent(&window)
        .set_title("Save Subtitles As")
        .set_file_name(&clean_name);
    if let Some(ext) = Path::new(&clean_name).extension().and_then(|s| s.to_str()) {
        let ext_lower = ext.to_ascii_lowercase();
        if !ext_lower.is_empty() {
            builder = builder.add_filter(format!("{} files", ext_lower.to_ascii_uppercase()), &[&ext_lower]);
        }
    }

    let picked = tauri::async_runtime::spawn_blocking(move || builder.blocking_save_file())
        .await
        .map_err(|e| format!("Save export dialog task failed: {}", e))?;

    let Some(picked_file) = picked else {
        return Ok(None);
    };
    let dest_path = picked_file
        .into_path()
        .map_err(|e| format!("Invalid destination path: {}", e))?;
    write_export_bytes(&dest_path, &bytes)?;
    Ok(Some(dest_path.to_string_lossy().into_owned()))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let token = generate_session_token();

    let initial_state = BackendState {
        token,
        runtime: Arc::new(Mutex::new(BackendRuntime {
            port: 0,
            base_url: String::new(),
            status: "not_started".to_string(),
            sidecar_mode: "initializing".to_string(),
            sidecar_path: None,
            log_path: None,
            ready_file_path: None,
            exit_code: None,
            last_error: None,
            generation: 0,
            child: None,
        })),
        shutting_down: Arc::new(AtomicBool::new(false)),
    };

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(initial_state)
        .setup(|app| {
            let handle = app.handle().clone();
            let state = handle.state::<BackendState>();
            if let Err(err) = spawn_backend_sidecar(&handle, &state) {
                eprintln!("[Subtitle Studio] Sidecar startup error: {}", err);
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_connection,
            restart_backend,
            stop_backend,
            get_desktop_info,
            pick_model_folder,
            save_export_file
        ])
        .build(tauri::generate_context!())
        .expect("Failed to build Subtitle Studio Tauri application");

    app.run(|app_handle, event| match event {
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            if let Some(state) = app_handle.try_state::<BackendState>() {
                if !state.shutting_down.swap(true, Ordering::Relaxed) {
                    shutdown_sidecar(&state);
                }
            }
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::{sanitize_export_filename, write_export_bytes};

    #[test]
    fn sanitize_export_filename_strips_invalid_chars_and_paths() {
        assert_eq!(sanitize_export_filename("..\\evil/demo:reel?.srt"), "demo_reel_.srt");
        assert_eq!(sanitize_export_filename("   "), "subtitles.srt");
        assert_eq!(sanitize_export_filename("BodyTempleM1Reel5.srt"), "BodyTempleM1Reel5.srt");
    }

    #[test]
    fn write_export_bytes_creates_parent_and_preserves_bom_srt() {
        let dir = std::env::temp_dir().join(format!("sub_exp_test_{}", std::process::id()));
        let dest = dir.join("nested").join("output.srt");
        let payload = b"\xEF\xBB\xBF1\r\n00:00:00,000 --> 00:00:01,000\r\nHello\r\n\r\n";
        write_export_bytes(&dest, payload).expect("write_export_bytes should succeed");
        let read_back = std::fs::read(&dest).expect("should read saved srt");
        assert_eq!(read_back, payload);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
