"""
packaging/pneumora_launcher.py
Standalone Windows launcher for Pneumora (Next.js static export + FastAPI + EfficientNetB0 + Grad-CAM).

Designed for PyInstaller (--onefile or --onedir) and read-only CD media:
- Uses portable relative paths via sys._MEIPASS / executable directory.
- Routes all writable caches (KERAS_HOME, TMP, MPLCONFIGDIR) to %LOCALAPPDATA% / %TEMP%.
- Serves the static Next.js frontend on http://localhost:3000.
- Serves the FastAPI + TensorFlow/Grad-CAM backend on http://localhost:8000.
- Automatically opens http://localhost:3000 in the user's default browser once healthy.
"""

import os
import sys
import time
import socket
import types
import threading
import webbrowser
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


def _get_resource_root() -> str:
    """Resolve bundled resource root across PyInstaller (--onefile/--onedir) and dev mode."""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _setup_writable_env() -> str:
    """Ensure TensorFlow/Keras/Matplotlib write only to a writable temp/AppData folder."""
    base_dir = (
        os.environ.get("LOCALAPPDATA")
        or os.environ.get("TEMP")
        or os.environ.get("TMP")
        or os.path.expanduser("~")
    )
    runtime_dir = os.path.join(base_dir, "PneumoraRuntime")
    keras_dir = os.path.join(runtime_dir, "keras")
    mpl_dir = os.path.join(runtime_dir, "mpl")
    os.makedirs(keras_dir, exist_ok=True)
    os.makedirs(mpl_dir, exist_ok=True)

    os.environ["KERAS_HOME"] = keras_dir
    os.environ["MPLCONFIGDIR"] = mpl_dir
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")
    return runtime_dir


def _install_matplotlib_stub_if_missing() -> None:
    """
    gradcam.py imports matplotlib.pyplot at module import time for CLI plotting,
    whereas the FastAPI inference endpoints never use pyplot. If matplotlib is
    excluded from the standalone bundle to save space, provide a lightweight stub.
    """
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        mpl = types.ModuleType("matplotlib")
        pyplot = types.ModuleType("matplotlib.pyplot")
        mpl.pyplot = pyplot
        sys.modules["matplotlib"] = mpl
        sys.modules["matplotlib.pyplot"] = pyplot


def _is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _create_frontend_handler(frontend_dir: str):
    class PneumoraStaticHandler(SimpleHTTPRequestHandler):
        extensions_map = {
            **SimpleHTTPRequestHandler.extensions_map,
            ".html": "text/html; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".mjs": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".ico": "image/x-icon",
            ".webp": "image/webp",
            ".webm": "video/webm",
            ".woff2": "font/woff2",
            ".woff": "font/woff",
            ".glb": "model/gltf-binary",
            ".gltf": "model/gltf+json",
        }

        def log_message(self, format, *args):
            # Keep console output clean and readable
            pass

        def translate_path(self, path: str) -> str:
            clean_path = path.split("?", 1)[0].split("#", 1)[0]
            resolved = super().translate_path(clean_path)

            if os.path.isfile(resolved):
                return resolved

            # Clean URL routing for Next.js static export (/analyze -> analyze.html)
            rel = clean_path.strip("/")
            if not rel:
                index_file = os.path.join(frontend_dir, "index.html")
                if os.path.isfile(index_file):
                    return index_file
            else:
                html_candidate = os.path.join(frontend_dir, f"{rel}.html")
                if os.path.isfile(html_candidate):
                    return html_candidate
                dir_index = os.path.join(frontend_dir, rel, "index.html")
                if os.path.isfile(dir_index):
                    return dir_index

            return resolved

    return partial(PneumoraStaticHandler, directory=frontend_dir)


def _start_frontend_server(frontend_dir: str, port: int = 3000) -> ThreadingHTTPServer:
    handler = _create_frontend_handler(frontend_dir)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _open_browser_when_ready(frontend_url: str, health_url: str, open_browser: bool = True) -> None:
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp_api:
                if resp_api.status == 200:
                    with urllib.request.urlopen(frontend_url, timeout=1.5) as resp_ui:
                        if resp_ui.status == 200:
                            print(f"\n[Ready] Pneumora UI available at: {frontend_url}")
                            print("Keep this window open while using Pneumora.")
                            print("Close this window or press Ctrl+C to shut down.\n")
                            if open_browser:
                                webbrowser.open(frontend_url)
                            return
        except Exception:
            pass
        time.sleep(0.5)
    print(f"[Info] Servers started. Please open {frontend_url} in your browser.")


def main() -> None:
    print("=" * 64)
    print("  PNEUMORA — Explainable AI Pneumonia Detection System")
    print("  Standalone Offline Edition (EfficientNetB0 + Grad-CAM)")
    print("=" * 64)

    frontend_port = int(os.environ.get("PNEUMORA_FRONTEND_PORT", "3000"))
    backend_port = int(os.environ.get("PNEUMORA_BACKEND_PORT", "8000"))
    open_browser = os.environ.get("PNEUMORA_NO_BROWSER", "0") != "1"

    runtime_dir = _setup_writable_env()
    resource_root = _get_resource_root()
    print(f"[Init] Resource directory : {resource_root}")
    print(f"[Init] Runtime cache dir  : {runtime_dir}")

    if resource_root not in sys.path:
        sys.path.insert(0, resource_root)

    # Check if already running
    if _is_port_in_use(frontend_port) and _is_port_in_use(backend_port):
        print(f"[Info] Pneumora appears to be already running on ports {frontend_port} and {backend_port}.")
        if open_browser:
            webbrowser.open(f"http://localhost:{frontend_port}")
        time.sleep(2)
        return

    frontend_dir = os.path.join(resource_root, "frontend_out")
    if not os.path.isdir(frontend_dir):
        # Fallback to dev export location if running unpackaged
        alt_dir = os.path.join(resource_root, "frontend", "out")
        if os.path.isdir(alt_dir):
            frontend_dir = alt_dir
        else:
            print(f"[Error] Static frontend directory not found at: {frontend_dir}")
            input("Press Enter to exit...")
            sys.exit(1)

    _install_matplotlib_stub_if_missing()

    print(f"[1/3] Starting Frontend UI server on http://localhost:{frontend_port} ...")
    frontend_server = _start_frontend_server(frontend_dir, port=frontend_port)

    print("[2/3] Loading TensorFlow & EfficientNetB0 model (first load may take a few seconds)...")
    import utils
    utils.PROJECT_ROOT = resource_root
    utils.DATASET_ROOT = os.path.join(resource_root, "processed_dataset")
    utils.TEST_DIR = os.path.join(utils.DATASET_ROOT, "test")
    utils.PLOTS_DIR = os.path.join(resource_root, "plots")
    utils.STAGE2_MODEL_PATH = os.path.join(resource_root, "pneumonia_efficientnetb0_finetuned.keras")
    utils.FINAL_MODEL_PATH = utils.STAGE2_MODEL_PATH

    import gradcam
    gradcam.GRADCAM_OUTPUT_DIR = os.path.join(resource_root, "gradcam_outputs")

    from backend import api as backend_api
    backend_api.PROJECT_ROOT = resource_root
    backend_api.TEST_DIR = utils.TEST_DIR
    backend_api.FINAL_MODEL_PATH = utils.FINAL_MODEL_PATH

    print(f"[3/3] Starting FastAPI AI Engine on http://localhost:{backend_port} ...")
    threading.Thread(
        target=_open_browser_when_ready,
        args=(f"http://localhost:{frontend_port}", f"http://127.0.0.1:{backend_port}/health", open_browser),
        daemon=True,
    ).start()

    import uvicorn
    try:
        uvicorn.run(
            backend_api.app,
            host="127.0.0.1",
            port=backend_port,
            log_level="warning",
            log_config=None,
        )
    except KeyboardInterrupt:
        print("\n[Shutdown] Stopping Pneumora servers...")
    finally:
        frontend_server.shutdown()


if __name__ == "__main__":
    main()
