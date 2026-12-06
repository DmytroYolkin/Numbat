"""Quick tunnel, terminal QR code, and self-signed HTTPS fallback (#51, CTL-05, R-11).

Pure Python stdlib (+ ``openssl`` CLI for self-signed X.509 cert generation and
optional ``cloudflared`` CLI for Cloudflare quick tunnels).
"""
from __future__ import annotations

from dataclasses import dataclass
from http.server import HTTPServer
from pathlib import Path
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
from typing import Callable

TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

# QR Versions 1..6 (Byte mode, ECC Level L): (total_codewords, data_codewords, ecc_codewords, alignment_centers)
_QR_SPECS = {
    1: (26, 19, 7, ()),
    2: (44, 34, 10, (6, 18)),
    3: (70, 55, 15, (6, 22)),
    4: (100, 80, 20, (6, 26)),
    5: (134, 108, 26, (6, 30)),
    6: (172, 136, 36, (6, 18, 34)),  # 2 blocks of 68 data + 18 ecc? Actually V6-L is 2 blocks of (68, 18) -> handled below
}
# Format info strings for ECC-L (01) + mask 0..7, precomputed with BCH + XOR 0x5412
_FORMAT_INFO = [0x77C4, 0x72F3, 0x7DAA, 0x789D, 0x662F, 0x6318, 0x6C41, 0x6976]


class TunnelError(RuntimeError):
    pass


def detect_lan_ip() -> str:
    """Return the host's primary LAN IPv4 address, falling back to 127.0.0.1."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        s.close()
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def ensure_self_signed_cert(cert_dir: Path, extra_ips: list[str] | None = None) -> tuple[Path, Path]:
    """Create or reuse a self-signed TLS cert+key in ``cert_dir`` for offline HTTPS fallback."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "cert.pem"
    key_path = cert_dir / "key.pem"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path
    openssl = shutil.which("openssl")
    if not openssl:
        raise TunnelError("openssl CLI not found; cannot generate self-signed TLS certificate")
    ips = ["127.0.0.1"] + [ip for ip in (extra_ips or []) if ip and ip != "127.0.0.1"]
    san = ",".join(["DNS:localhost"] + [f"IP:{ip}" for ip in ips])
    cnf_text = (
        "[req]\n"
        "prompt = no\n"
        "distinguished_name = dn\n"
        "x509_extensions = v3_req\n"
        "[dn]\n"
        "CN = numbat-control\n"
        "[v3_req]\n"
        f"subjectAltName = {san}\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False, encoding="utf-8") as tmp:
        tmp.write(cnf_text)
        cnf_path = Path(tmp.name)
    try:
        cmd = [
            openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(key_path), "-out", str(cert_path),
            "-days", "365", "-config", str(cnf_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        cnf_path.unlink(missing_ok=True)
    if res.returncode != 0:
        raise TunnelError(f"openssl failed: {res.stderr.strip() or res.stdout.strip()}")
    return cert_path, key_path


def wrap_server_tls(httpd: HTTPServer, cert_path: Path, key_path: Path) -> None:
    """Wrap an existing HTTPServer socket with TLS."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)


@dataclass
class QuickTunnel:
    """Manage a ``cloudflared tunnel --url ...`` subprocess and capture its public URL."""

    local_url: str
    binary: str = "cloudflared"
    log: Callable[[str], None] = lambda _m: None

    def __post_init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._url: str | None = None
        self._ready = threading.Event()
        self._lines: list[str] = []

    @property
    def url(self) -> str | None:
        return self._url

    def start(self, timeout_s: float = 15.0) -> str:
        exe = shutil.which(self.binary)
        if not exe:
            raise TunnelError(f"{self.binary!r} not found on PATH")
        self._proc = subprocess.Popen(
            [exe, "tunnel", "--url", self.local_url],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._read_loop, daemon=True).start()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._ready.wait(0.1):
                assert self._url is not None
                return self._url
            if self._proc.poll() is not None:
                break
        tail = " | ".join(self._lines[-5:])
        self.stop()
        raise TunnelError(f"cloudflared did not publish a trycloudflare.com URL within {timeout_s:.0f} s ({tail})")

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            s = line.strip()
            if s:
                self._lines.append(s)
                if len(self._lines) > 30:
                    self._lines.pop(0)
            m = TRYCLOUDFLARE_RE.search(s)
            if m and self._url is None:
                self._url = m.group(0)
                self._ready.set()

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None


# ------------------------------------------------------------------ Pure-Python QR (Byte mode, ECC-L, V1..V5)
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_encode(data: list[int], nsym: int) -> list[int]:
    gen = [1]
    for i in range(nsym):
        nxt = [0] * (len(gen) + 1)
        for j, g in enumerate(gen):
            nxt[j] ^= g
            nxt[j + 1] ^= _gf_mul(g, _GF_EXP[i])
        gen = nxt
    rem = list(data) + [0] * nsym
    for i in range(len(data)):
        coef = rem[i]
        if coef != 0:
            for j in range(1, len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], coef)
    return rem[len(data):]


def qr_matrix(text: str) -> list[list[bool]]:
    """Encode UTF-8 text (up to 106 bytes) into a QR code boolean matrix (Versions 1..5, ECC-L)."""
    raw = text.encode("utf-8")
    ver = next((v for v in (1, 2, 3, 4, 5) if len(raw) + 2 <= _QR_SPECS[v][1]), None)
    if ver is None:
        raise ValueError(f"QR payload too long ({len(raw)} bytes > 106 bytes)")
    total_cw, data_cw, ecc_cw, align = _QR_SPECS[ver]
    bits: list[int] = [0, 1, 0, 0]  # Byte mode (0100)
    for shift in range(7, -1, -1):
        bits.append((len(raw) >> shift) & 1)
    for b in raw:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)
    bits.extend([0] * min(4, data_cw * 8 - len(bits)))
    while len(bits) % 8:
        bits.append(0)
    codewords = [sum(bits[i + j] << (7 - j) for j in range(8)) for i in range(0, len(bits), 8)]
    pad = (0xEC, 0x11)
    idx = 0
    while len(codewords) < data_cw:
        codewords.append(pad[idx % 2])
        idx += 1
    full_cw = codewords + _rs_encode(codewords, ecc_cw)
    assert len(full_cw) == total_cw

    size = 17 + 4 * ver
    grid: list[list[bool | None]] = [[None] * size for _ in range(size)]

    def set_mod(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r][c] = val

    def finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if not (0 <= r < size and 0 <= c < size):
                    continue
                in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                on_border = dr in (0, 6) or dc in (0, 6)
                in_center = 2 <= dr <= 4 and 2 <= dc <= 4
                grid[r][c] = in_outer and (on_border or in_center)

    finder(0, 0)
    finder(0, size - 7)
    finder(size - 7, 0)
    for r0 in align:
        for c0 in align:
            if grid[r0][c0] is not None:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    set_mod(r0 + dr, c0 + dc, max(abs(dr), abs(dc)) != 1)
    for i in range(8, size - 8):
        if grid[6][i] is None:
            grid[6][i] = (i % 2 == 0)
        if grid[i][6] is None:
            grid[i][6] = (i % 2 == 0)
    grid[size - 8][8] = True  # dark module
    # Reserve format info strips
    for i in range(9):
        if grid[8][i] is None:
            grid[8][i] = False
        if grid[i][8] is None:
            grid[i][8] = False
    for i in range(8):
        grid[8][size - 1 - i] = False
        if i < 7:
            grid[size - 1 - i][8] = False

    bit_stream = [((cw >> s) & 1) == 1 for cw in full_cw for s in range(7, -1, -1)]
    bit_idx = 0
    col = size - 1
    up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if grid[r][c] is None:
                    bit = bit_stream[bit_idx] if bit_idx < len(bit_stream) else False
                    bit_idx += 1
                    grid[r][c] = bit ^ (((r + c) % 2) == 0)  # mask 0
        col -= 2
        up = not up

    fmt = _FORMAT_INFO[0]
    for i in range(6):
        bit = ((fmt >> (14 - i)) & 1) == 1
        grid[8][i] = bit
        grid[size - 1 - i][8] = bit
    grid[8][7] = ((fmt >> 8) & 1) == 1
    grid[size - 7][8] = ((fmt >> 8) & 1) == 1
    grid[8][8] = ((fmt >> 7) & 1) == 1
    grid[7][8] = ((fmt >> 6) & 1) == 1
    for i in range(6):
        bit = ((fmt >> (5 - i)) & 1) == 1
        grid[5 - i][8] = bit
        grid[8][size - 6 + i] = bit
    return [[bool(cell) for cell in row] for row in grid]


def render_qr_terminal(text: str, quiet: int = 2) -> str:
    """Render a compact UTF-8 half-block QR code for terminal display."""
    if len(text.encode("utf-8")) > 106:
        qrencode = shutil.which("qrencode")
        if qrencode:
            res = subprocess.run([qrencode, "-t", "ANSIUTF8", text], capture_output=True, text=True, check=False)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.rstrip("\n")
    mat = qr_matrix(text)
    n = len(mat)
    w = n + 2 * quiet
    padded = [[False] * w for _ in range(quiet)] + [
        [False] * quiet + row + [False] * quiet for row in mat
    ] + [[False] * w for _ in range(quiet)]
    lines = []
    for r in range(0, len(padded), 2):
        top = padded[r]
        bot = padded[r + 1] if r + 1 < len(padded) else [False] * w
        row_chars = []
        for t, b in zip(top, bot):
            if t and b:
                row_chars.append("█")
            elif t:
                row_chars.append("▀")
            elif b:
                row_chars.append("▄")
            else:
                row_chars.append(" ")
        lines.append("".join(row_chars))
    return "\n".join(lines)
