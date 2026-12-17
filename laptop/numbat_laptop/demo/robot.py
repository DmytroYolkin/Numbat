"""HTTP client for the robot pages (navigation :8888, VLA :8892, robot agent :8893)."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

SERVICES = ("nav", "vla", "agent")


class RobotError(RuntimeError):
    """A robot page could not be reached or refused the request."""


class RobotLink:
    """JSON GET/POST to the robot pages, plus a background poller that keeps the latest status of each.

    ``urls`` maps service name to base URL, e.g. ``{"nav": "http://10.32.4.57:8888"}``.
    """

    def __init__(self, urls: dict[str, str], timeout_s: float = 3.0):
        self.urls = {k: v.rstrip("/") for k, v in urls.items()}
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {
            s: {"ok": False, "data": None, "t": 0.0, "error": "not polled yet"} for s in SERVICES}
        self._stop = threading.Event()
        self.bytes_in: dict[str, int] = {s: 0 for s in SERVICES}   # status/command traffic, for the dashboard

    @classmethod
    def for_host(cls, host: str, nav_port: int = 8888, vla_port: int = 8892, agent_port: int = 8893) -> "RobotLink":
        return cls({"nav": f"http://{host}:{nav_port}", "vla": f"http://{host}:{vla_port}",
                    "agent": f"http://{host}:{agent_port}"})

    def url(self, service: str, path: str) -> str:
        return self.urls[service] + "/" + path.lstrip("/")

    def _request(self, req: urllib.request.Request, timeout_s: float | None, service: str = "") -> dict:
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                raw = resp.read()
            if service in self.bytes_in:
                self.bytes_in[service] += len(raw) + len(req.data or b"") + 200   # + rough header size
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError:
                body = {}
            msg = body.get("message") if isinstance(body, dict) else None
            raise RobotError(msg or f"HTTP {exc.code} from {req.full_url}") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise RobotError(f"{req.full_url} unreachable ({reason})") from exc
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError as exc:
            raise RobotError(f"{req.full_url} did not return JSON") from exc

    def get(self, service: str, path: str, timeout_s: float | None = None) -> dict:
        return self._request(urllib.request.Request(self.url(service, path)), timeout_s, service)

    def post(self, service: str, path: str, body: dict | None = None, timeout_s: float | None = None) -> dict:
        data = json.dumps(body or {}).encode("utf-8")
        req = urllib.request.Request(self.url(service, path), data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        out = self._request(req, timeout_s, service)
        if isinstance(out, dict) and out.get("ok") is False:
            raise RobotError(out.get("message") or f"{service} refused {path}")
        return out

    # --- latest status, kept fresh by poll() -------------------------------------------------
    STATUS_PATHS = {"nav": "/state", "vla": "/api/status", "agent": "/api/status"}

    def refresh(self, service: str) -> None:
        try:
            data = self.get(service, self.STATUS_PATHS[service], timeout_s=2.0)
            entry = {"ok": True, "data": data, "t": time.time(), "error": ""}
        except RobotError as exc:
            with self._lock:
                old = self._cache[service]
            entry = {"ok": False, "data": old["data"], "t": old["t"], "error": str(exc)}
        with self._lock:
            self._cache[service] = entry

    def latest(self, service: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._cache[service])

    def start_polling(self, periods_s: dict[str, float] | None = None) -> None:
        periods = {"nav": 0.4, "vla": 0.3, "agent": 1.0, **(periods_s or {})}
        for service, period in periods.items():
            threading.Thread(target=self._poll_loop, args=(service, period), daemon=True,
                             name=f"poll-{service}").start()

    def _poll_loop(self, service: str, period: float) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.refresh(service)
            self._stop.wait(max(0.05, period - (time.monotonic() - t0)) if self.latest(service)["ok"] else 2.0)

    def stop(self) -> None:
        self._stop.set()
