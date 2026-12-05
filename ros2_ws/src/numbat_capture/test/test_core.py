"""PairThrottle: stamp parsing, colour/depth pairing and rate limiting by capture stamp (#111)."""
from __future__ import annotations

import pytest
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Image

from numbat_capture.core import NS_PER_S, PairThrottle, cdr_restamp, cdr_stamp_ns

MS = 1_000_000


def image(stamp_ns: int, tag: str = "c") -> bytes:
    msg = Image(height=1, width=1, encoding="mono8", step=1, data=[ord(tag[0])])
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, NS_PER_S)
    msg.header.frame_id = tag
    return serialize_message(msg)


def info(stamp_ns: int) -> bytes:
    msg = CameraInfo(width=640, height=400)
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, NS_PER_S)
    return serialize_message(msg)


def stream(throttle: PairThrottle, seconds: float, hz: float = 30.0, depth_offset_ns: int = 0,
           depth_first: bool = False, t0: int = 1_700_000_000 * NS_PER_S):
    """Feed a camera stream; return the emitted pairs."""
    out = []
    for i in range(int(seconds * hz)):
        t = t0 + int(i * NS_PER_S / hz)
        throttle.add_info(info(t))
        steps = [("d", t + depth_offset_ns), ("c", t)] if depth_first else [("c", t), ("d", t + depth_offset_ns)]
        for kind, s in steps:
            out += throttle.add_color(image(s, "c")) if kind == "c" else throttle.add_depth(image(s, "d"))
    return out


@pytest.mark.parametrize("stamp_ns", [0, 1, NS_PER_S - 1, 1_733_000_000 * NS_PER_S + 123_456_789])
def test_cdr_stamp_roundtrip(stamp_ns):
    assert cdr_stamp_ns(image(stamp_ns)) == stamp_ns
    assert cdr_stamp_ns(info(stamp_ns)) == stamp_ns
    assert cdr_stamp_ns(cdr_restamp(info(5), stamp_ns)) == stamp_ns


def test_restamp_keeps_the_rest_of_the_message():
    from rclpy.serialization import deserialize_message

    msg = deserialize_message(cdr_restamp(info(5), 7 * NS_PER_S + 9), CameraInfo)
    assert (msg.width, msg.height) == (640, 400)
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (7, 9)


def test_cdr_stamp_big_endian():
    data = bytes([0, 0, 0, 0]) + (3).to_bytes(4, "big") + (4).to_bytes(4, "big")
    assert cdr_stamp_ns(data) == 3 * NS_PER_S + 4
    with pytest.raises(ValueError):
        cdr_stamp_ns(b"\x00\x01")


@pytest.mark.parametrize("depth_first", [False, True])
def test_one_hz_from_thirty_hz_pairs_match(depth_first):
    th = PairThrottle(max_rate_hz=1.0)
    pairs = stream(th, seconds=10.0, depth_first=depth_first)
    assert len(pairs) == 10  # first frame, then the first frame >= 1 s later, ...
    gaps = [b.stamp_ns - a.stamp_ns for a, b in zip(pairs, pairs[1:])]
    assert min(gaps) >= NS_PER_S
    assert max(gaps) < NS_PER_S + 34 * MS  # never skips a whole extra frame period
    for p in pairs:
        assert cdr_stamp_ns(p.color) == p.stamp_ns
        assert cdr_stamp_ns(p.depth) == p.stamp_ns
        assert cdr_stamp_ns(p.info) == p.stamp_ns
        assert p.skew_ns == 0
    assert th.counts["pairs_out"] == 10
    assert th.counts["color_in"] == th.counts["depth_in"] == 300


def test_depth_within_skew_pairs_and_outside_does_not():
    th = PairThrottle(max_rate_hz=1.0, max_skew_ns=20 * MS)
    pairs = stream(th, seconds=3.0, depth_offset_ns=11 * MS)  # e.g. unsynchronised sensors
    assert len(pairs) == 3
    assert all(p.skew_ns == 11 * MS for p in pairs)
    assert all(cdr_stamp_ns(p.depth) - p.stamp_ns == 11 * MS for p in pairs)

    th = PairThrottle(max_rate_hz=1.0, max_skew_ns=5 * MS)
    assert stream(th, seconds=3.0, depth_offset_ns=11 * MS) == []
    assert th.counts["unmatched"] > 0


def test_picks_the_closest_depth():
    th = PairThrottle(max_rate_hz=1.0, max_skew_ns=20 * MS)
    t = 10 * NS_PER_S
    assert th.add_depth(image(t - 15 * MS, "d")) == []
    assert th.add_depth(image(t + 4 * MS, "d")) == []
    [pair] = th.add_color(image(t))
    assert cdr_stamp_ns(pair.depth) == t + 4 * MS


def test_waits_for_the_exact_depth_instead_of_taking_an_earlier_one():
    """Mock/driver timer jitter: frames 14 ms apart. The colour frame must wait for its own depth."""
    th = PairThrottle(max_rate_hz=1.0, max_skew_ns=20 * MS)
    t = 30 * NS_PER_S
    assert th.add_depth(image(t - 14 * MS, "d")) == []
    assert th.add_color(image(t)) == []  # depth stream has not passed t yet: wait
    [pair] = th.add_depth(image(t, "d"))
    assert pair.skew_ns == 0 and cdr_stamp_ns(pair.depth) == t


def test_depth_stamped_earlier_than_colour_pairs_one_frame_later():
    th = PairThrottle(max_rate_hz=1.0, max_skew_ns=20 * MS)
    pairs = stream(th, seconds=3.0, depth_offset_ns=-11 * MS)
    assert len(pairs) == 3 and all(p.skew_ns == 11 * MS for p in pairs)


def test_no_rate_limit_and_colour_only():
    th = PairThrottle(max_rate_hz=0.0)
    assert len(stream(th, seconds=1.0)) == 30
    th = PairThrottle(max_rate_hz=2.0, require_depth=False)
    pairs = stream(th, seconds=5.0)
    assert len(pairs) == 10 and all(p.depth is None for p in pairs)


def test_info_restamped_when_no_exact_match_and_missing_info():
    th = PairThrottle(max_rate_hz=1.0)
    t = 20 * NS_PER_S
    th.add_depth(image(t, "d"))
    [pair] = th.add_color(image(t))
    assert pair.info is None and th.counts["no_info"] == 1
    th.add_info(info(t + 500 * MS))  # stamped differently from the next frame
    th.add_depth(image(t + 2 * NS_PER_S, "d"))
    [pair] = th.add_color(image(t + 2 * NS_PER_S))
    assert cdr_stamp_ns(pair.info) == t + 2 * NS_PER_S


def test_stamps_going_back_restart_the_limit():
    th = PairThrottle(max_rate_hz=1.0)
    first = stream(th, seconds=3.0, t0=100 * NS_PER_S)
    again = stream(th, seconds=3.0, t0=50 * NS_PER_S)  # bag restarted
    assert len(first) == 3 and len(again) == 3
    assert th.counts["stamp_reset"] == 1


def test_bag_replayed_fast_keeps_capture_spacing():
    """The limit uses stamps, so pushing 10 s of frames at once still gives 1 s spacing."""
    th = PairThrottle(max_rate_hz=0.5)
    pairs = stream(th, seconds=10.0)
    assert len(pairs) == 5
    assert all(b.stamp_ns - a.stamp_ns >= 2 * NS_PER_S for a, b in zip(pairs, pairs[1:]))
