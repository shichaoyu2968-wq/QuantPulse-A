"""Desktop launcher for QuantPulse-A (Windows PyInstaller entrypoint)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.request
import webbrowser


def _configure_console_utf8() -> None:
    """Prevent Windows GBK console encoding crashes on Chinese/emoji log output."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _resolve_bundle_dir() -> Path:
    """Locate directory containing app.py in both PyInstaller frozen and dev modes."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass)
        if (candidate / "app.py").exists():
            return candidate
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    for path in (exe_dir, exe_dir / "_internal", Path(__file__).resolve().parent):
        if (path / "app.py").exists():
            return path
    return Path(__file__).resolve().parent


def _find_free_port(preferred: int = 8501, max_attempts: int = 50) -> int:
    """Return `preferred` if available on 127.0.0.1, otherwise pick the next free port."""
    for port in range(preferred, preferred + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_and_open_browser(url: str, health_url: str, timeout_sec: float = 60.0) -> None:
    """Poll local Streamlit health endpoint (bypassing system proxy) and open default browser."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with opener.open(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    print(f"[QuantPulse-A] 服务已就绪，正在打开浏览器: {url}", flush=True)
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.35)
    print(f"[QuantPulse-A] 请手动在浏览器中打开: {url}", flush=True)


def main() -> None:
    _configure_console_utf8()

    parser = argparse.ArgumentParser(description="QuantPulse-A Desktop Launcher")
    parser.add_argument("--port", type=int, default=8501, help="Preferred local port (default: 8501)")
    parser.add_argument("--no-browser", action="store_true", help="Start server without auto-opening browser")
    args, _ = parser.parse_known_args()

    bundle_dir = _resolve_bundle_dir()
    app_path = bundle_dir / "app.py"
    if not app_path.exists():
        print(f"[ERROR] 未找到入口脚本: {app_path}", flush=True)
        sys.exit(1)

    # Ensure bundled project modules are importable when Streamlit runs app.py
    bundle_str = str(bundle_dir)
    if bundle_str not in sys.path:
        sys.path.insert(0, bundle_str)

    # Force production mode so Streamlit serves its bundled static assets cleanly
    os.environ["STREAMLIT_GLOBAL_DEVELOPMENT_MODE"] = "false"
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    port = _find_free_port(preferred=args.port)
    url = f"http://127.0.0.1:{port}"
    health_url = f"{url}/_stcore/health"

    print("=" * 60, flush=True)
    print("  QuantPulse-A 量化金融分析终端正在启动...", flush=True)
    print(f"  本地访问地址: {url}", flush=True)
    print("  提示: 请保持此窗口开启；关闭窗口或按 Ctrl+C 即可退出服务", flush=True)
    print("=" * 60, flush=True)

    no_browser = args.no_browser or os.environ.get("QUANTPULSE_NO_BROWSER", "").strip() in ("1", "true", "yes")
    if not no_browser:
        threading.Thread(
            target=_wait_and_open_browser,
            args=(url, health_url),
            daemon=True,
        ).start()

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--global.developmentMode=false",
        "--browser.gatherUsageStats=false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
