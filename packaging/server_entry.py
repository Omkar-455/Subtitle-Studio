"""Frozen desktop sidecar entrypoint for Subtitle Studio 2.0 backend."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import signal
import socket
import sys
import threading
import time
import traceback
from pathlib import Path


def _bootstrap_frozen_environment() -> None:
    """Ensure sidecar binary directories and bundled CUDA/FFmpeg binaries resolve cleanly when frozen."""
    os.environ.setdefault("SUBTITLE_STUDIO_DESKTOP", "1")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    candidate_dirs: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidate_dirs.append(exe_dir)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass).resolve()
            candidate_dirs.append(mp)
            nvidia_dir = mp / "nvidia"
            if nvidia_dir.exists():
                candidate_dirs.extend(p / "bin" for p in nvidia_dir.iterdir() if (p / "bin").exists())
            ct2_dir = mp / "ctranslate2"
            if ct2_dir.exists():
                candidate_dirs.append(ct2_dir)
            ort_dir = mp / "onnxruntime" / "capi"
            if ort_dir.exists():
                candidate_dirs.append(ort_dir)
    else:
        root_dir = Path(__file__).resolve().parents[1]
        if str(root_dir) not in sys.path:
            sys.path.insert(0, str(root_dir))

    existing = [str(d) for d in candidate_dirs if d.exists()]
    if existing:
        cur_path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(existing) + (os.pathsep + cur_path if cur_path else "")
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            for d in existing:
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass


def _start_parent_watchdog(parent_pid: int) -> None:
    """Exit cleanly if the Tauri parent process vanishes unexpectedly."""
    if parent_pid <= 0:
        return

    def _watch() -> None:
        import psutil

        while True:
            time.sleep(0.8)
            try:
                proc = psutil.Process(parent_pid)
                if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                    break
            except Exception:
                break
        try:
            from app.main import _graceful_backend_shutdown

            _graceful_backend_shutdown()
        finally:
            os._exit(0)

    threading.Thread(target=_watch, name="tauri-parent-watchdog", daemon=True).start()


def _write_ready_file(ready_file: Path | None, host: str, port: int) -> None:
    if not ready_file:
        return
    ready_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_url": f"http://{host}:{port}",
        "host": host,
        "port": port,
        "pid": os.getpid(),
    }
    tmp = ready_file.with_name(f".{ready_file.name}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, ready_file)


def main() -> None:
    multiprocessing.freeze_support()
    _bootstrap_frozen_environment()

    parser = argparse.ArgumentParser(description="Subtitle Studio 2.0 Desktop Backend Sidecar")
    parser.add_argument("--host", default=os.getenv("SUBTITLE_STUDIO_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("SUBTITLE_STUDIO_PORT", "8000")))
    parser.add_argument("--parent-pid", type=int, default=int(os.getenv("SUBTITLE_STUDIO_PARENT_PID", "0")))
    parser.add_argument("--ready-file", type=Path, default=None)
    parser.add_argument("--log-level", default=os.getenv("SUBTITLE_STUDIO_LOG_LEVEL", "info"))
    args = parser.parse_args()

    from app.config import configure_ct2_memory_safety, configure_cuda_dll_paths

    configure_cuda_dll_paths()
    configure_ct2_memory_safety()
    from app.main import _graceful_backend_shutdown, app as fastapi_app

    import uvicorn

    def _on_signal(_signum: int, _frame: object) -> None:
        _graceful_backend_shutdown()
        raise SystemExit(0)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except Exception:
                pass

    if args.parent_pid > 0:
        _start_parent_watchdog(args.parent_pid)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, int(args.port)))
    sock.listen(128)
    actual_port = int(sock.getsockname()[1])
    os.environ["SUBTITLE_STUDIO_HOST"] = args.host
    os.environ["SUBTITLE_STUDIO_PORT"] = str(actual_port)

    class _NotifyingServer(uvicorn.Server):
        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            await super().startup(sockets=sockets)
            _write_ready_file(args.ready_file, args.host, actual_port)
            print(f"SUBTITLE_STUDIO_LISTENING http://{args.host}:{actual_port}", flush=True)

    config = uvicorn.Config(
        fastapi_app,
        host=args.host,
        port=actual_port,
        log_level=args.log_level,
        workers=1,
        reload=False,
        access_log=False,
    )
    server = _NotifyingServer(config)
    try:
        server.run(sockets=[sock])
    finally:
        try:
            sock.close()
        except OSError:
            pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
