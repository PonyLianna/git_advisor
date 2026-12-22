"""FastAPI + Uvicorn viewer server; keeps the `Viewer` thread API for compatibility."""

from __future__ import annotations

import socket
from pathlib import Path
from threading import Thread
import webbrowser

import uvicorn

from git_advisor.interfaces.api.app import create_app

ASSETS = Path(__file__).with_name("web")


class Viewer:
    """Bind a localhost socket and serve the FastAPI app in a background thread."""

    def __init__(self, database: Path, port: int, *, read_only: bool = False, forecast_only: bool = False):
        self.database = Path(database).resolve()
        self.forecast_only = bool(forecast_only or read_only)
        self.read_only = self.forecast_only
        if port == 0:
            port = 0
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(128)
        self._listener = listener
        self.server_port = listener.getsockname()[1]
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}"
        app = create_app(self.database, read_only=self.forecast_only, static_dir=ASSETS)
        config = uvicorn.Config(app, host="127.0.0.1", port=self.server_port, log_level="error",
                                lifespan="off", access_log=False)
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None
        self._thread: Thread | None = None
        self._closed = False

    def __enter__(self) -> "Viewer":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.shutdown()
        self.server_close()

    def serve_forever(self) -> None:
        self._server.run(sockets=[self._listener])

    def shutdown(self) -> None:
        self._server.should_exit = True

    def server_close(self) -> None:
        self._closed = True
        if self._listener.fileno() >= 0:
            try:
                self._listener.close()
            except OSError:
                pass


def serve(database: Path, port: int, open_browser: bool, *, forecast_only: bool = False) -> None:
    with Viewer(database, port, forecast_only=forecast_only) as server:
        service = "Read-only API" if forecast_only else "Project Graph"
        print(f"{service} is available at {server.url}", flush=True)
        if open_browser and not forecast_only:
            Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
