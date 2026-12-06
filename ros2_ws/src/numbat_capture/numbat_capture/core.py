"""Pairing and rate limiting of serialized camera messages (no ROS imports, unit-testable).

Messages stay CDR-serialized end to end: the capture node subscribes raw, reads only the header
stamp from the first bytes, and republishes the same bytes. Nothing is deserialized, so a 30 Hz
colour + depth stream costs almost no CPU on the Jetson.

Rate limit: by **capture stamp**, not arrival time. Two emitted pairs are at least
``1 / max_rate_hz`` apart in camera time, which is what the dataset needs ("frames at least 1 s
apart", #39 / #43) and holds when a bag is replayed faster or slower than real time.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import struct

NS_PER_S = 1_000_000_000


def cdr_stamp_ns(data: bytes) -> int:
    """header.stamp of a serialized message whose first field is std_msgs/Header (Image, CameraInfo).

    Bytes 0-1 are the encapsulation id (odd = little endian: CDR_LE 0x0001, CDR2_LE 0x0007 ...);
    the stamp (int32 sec, uint32 nanosec) follows at offset 4.
    """
    if len(data) < 12:
        raise ValueError(f"serialized message too short for a header stamp ({len(data)} bytes)")
    fmt = "<iI" if data[1] & 1 else ">iI"
    sec, nanosec = struct.unpack_from(fmt, data, 4)
    return sec * NS_PER_S + nanosec


def cdr_restamp(data: bytes, stamp_ns: int) -> bytes:
    """Copy of ``data`` with header.stamp replaced (used to stamp a camera_info like its image)."""
    fmt = "<iI" if data[1] & 1 else ">iI"
    out = bytearray(data)
    struct.pack_into(fmt, out, 4, stamp_ns // NS_PER_S, stamp_ns % NS_PER_S)
    return bytes(out)


@dataclass
class Pair:
    stamp_ns: int          # colour stamp (the pair's stamp)
    color: bytes
    depth: bytes | None    # None only when require_depth is False
    info: bytes | None     # None until a camera_info has arrived
    skew_ns: int = 0       # |depth stamp - colour stamp|


@dataclass
class PairThrottle:
    """Match colour and depth by stamp and pass at most one pair per ``1 / max_rate_hz`` seconds.

    max_rate_hz <= 0 disables the rate limit (every matched pair passes).
    max_skew_ns: largest |colour - depth| stamp difference accepted as a pair.
    history: how many recent messages of each stream wait for their partner.
    add_color / add_depth return the pairs decided by that message (a list, usually 0 or 1).
    """

    max_rate_hz: float = 1.0
    max_skew_ns: int = 20_000_000
    require_depth: bool = True
    history: int = 8
    colors: deque = field(init=False)
    depths: deque = field(init=False)
    infos: deque = field(init=False)
    last_out_ns: int | None = None
    counts: dict = field(default_factory=lambda: {
        "color_in": 0, "depth_in": 0, "info_in": 0, "pairs_out": 0,
        "not_due": 0, "unmatched": 0, "no_info": 0, "stamp_reset": 0,
    })

    def __post_init__(self) -> None:
        self.colors = deque(maxlen=self.history)
        self.depths = deque(maxlen=self.history)
        self.infos = deque(maxlen=self.history)

    @property
    def period_ns(self) -> int:
        return int(NS_PER_S / self.max_rate_hz) if self.max_rate_hz > 0 else 0

    # ------------------------------------------------------------------ input
    def add_info(self, data: bytes, stamp_ns: int | None = None) -> None:
        self.counts["info_in"] += 1
        self.infos.append((cdr_stamp_ns(data) if stamp_ns is None else stamp_ns, data))

    def add_color(self, data: bytes, stamp_ns: int | None = None) -> list[Pair]:
        """Add a colour frame; return the pairs that are now decided (usually none or one)."""
        self.counts["color_in"] += 1
        stamp = cdr_stamp_ns(data) if stamp_ns is None else stamp_ns
        self._check_reset(stamp)
        if not self._due(stamp):
            self.counts["not_due"] += 1  # stays not due: last_out_ns only grows
            return []
        if not self.require_depth:
            return [self._emit(stamp, data, None, None)]
        if len(self.colors) == self.colors.maxlen:
            self.counts["unmatched"] += 1  # oldest waiting colour frame never got a depth decision
        self.colors.append((stamp, data))
        return self._decide()

    def add_depth(self, data: bytes, stamp_ns: int | None = None) -> list[Pair]:
        self.counts["depth_in"] += 1
        stamp = cdr_stamp_ns(data) if stamp_ns is None else stamp_ns
        if not self.require_depth:
            return []
        if self.depths and stamp < self.depths[-1][0]:
            self.depths.clear()  # depth stamps went back (bag restarted)
        self.depths.append((stamp, data))
        return self._decide()

    # ------------------------------------------------------------------ helpers
    def _decide(self) -> list[Pair]:
        """Pair waiting colour frames once the depth stream has passed them.

        A colour frame is decided only when a depth frame with a stamp >= its own has arrived:
        per-stream stamps grow, so no closer depth can come later. Pairing greedily on arrival
        would take the previous depth frame whenever the exact partner is a few ms late.
        """
        out = []
        while self.colors:
            stamp, data = self.colors[0]
            if not self._due(stamp):
                self.colors.popleft()
                continue
            if not self.depths or self.depths[-1][0] < stamp:
                break  # its depth frame may still come
            self.colors.popleft()
            match = self._closest(self.depths, stamp)
            if match is None:
                self.counts["unmatched"] += 1
                continue
            out.append(self._emit(stamp, data, match[1], match[0]))
        return out

    def _due(self, stamp: int) -> bool:
        return self.last_out_ns is None or stamp - self.last_out_ns >= self.period_ns

    def _check_reset(self, stamp: int) -> None:
        """Stamps going back (bag restarted, sim time reset): start the rate limit again."""
        if self.last_out_ns is not None and stamp < self.last_out_ns:
            self.counts["stamp_reset"] += 1
            self.last_out_ns = None
            self.colors.clear()
            self.depths.clear()

    def _closest(self, buf: deque, stamp: int):
        best = None
        for item in buf:
            d = abs(item[0] - stamp)
            if d <= self.max_skew_ns and (best is None or d < abs(best[0] - stamp)):
                best = item
        return best

    def _info_for(self, stamp: int) -> bytes | None:
        if not self.infos:
            self.counts["no_info"] += 1
            return None
        for s, data in reversed(self.infos):
            if s == stamp:
                return data
        return cdr_restamp(self.infos[-1][1], stamp)

    def _emit(self, stamp: int, color: bytes, depth: bytes | None, depth_stamp: int | None) -> Pair:
        self.last_out_ns = stamp
        if depth_stamp is not None:
            # Depth frames before the chosen one can no longer be the closest to a later colour frame.
            while self.depths and self.depths[0][0] < depth_stamp:
                self.depths.popleft()
        self.counts["pairs_out"] += 1
        skew = abs(depth_stamp - stamp) if depth_stamp is not None else 0
        return Pair(stamp_ns=stamp, color=color, depth=depth, info=self._info_for(stamp), skew_ns=skew)
