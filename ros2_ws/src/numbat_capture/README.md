# numbat_capture

Rate-limited dataset frame capture (#111). The `frame_capture` node republishes **matching colour +
depth + camera_info triples** at most `max_rate_hz` times per second. The labelling pipeline (#39)
and the floor-frame capture (#43) only need frames at least 1 s apart, so recording the full 30 Hz
camera stream (≈ 38 MB/s raw) mostly fills the disk with frames that are thrown away later.

Most people use it through the bag preset:

```bash
./tools/record_frames.sh --duration 600 --output /group/bags/session1_frames   # <= 1 Hz
./tools/record_perception.sh --max-rate 2 --duration 600                        # any rate
```

The preset starts the node, waits until it advertises `/capture/color/image_raw` and records the
`/capture/*` topics in place of the three `/camera/*` topics. It keeps every other perception topic.
The node is stopped when recording ends.

## Topics

| Direction | Topic (parameter) | QoS |
|---|---|---|
| in | `camera/color/image_raw` (`color_topic`) | `SENSOR` |
| in | `camera/depth/image_raw` (`depth_topic`) | `SENSOR` |
| in | `camera/color/camera_info` (`info_topic`) | `SENSOR` |
| out | `capture/color/image_raw` (`out_color_topic`) | `RELIABLE` |
| out | `capture/depth/image_raw` (`out_depth_topic`) | `RELIABLE` |
| out | `capture/color/camera_info` (`out_info_topic`) | `RELIABLE` |

The outputs are the **same serialized bytes** as the inputs. The node subscribes raw, reads only
the header stamp and republishes, so it never deserializes an image.

Every output triple shares one stamp, the colour stamp:
- the depth frame is the one with the closest stamp within `max_pair_skew_ms`;
- camera_info is the one with the same stamp, otherwise the latest camera_info restamped.

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `max_rate_hz` | 1.0 | At most this many triples per second, **by capture stamp**: consecutive triples are ≥ 1/rate apart in camera time, also when a bag is replayed faster or slower. ≤ 0 = no limit (pairing only). |
| `max_pair_skew_ms` | 20.0 | Largest colour/depth stamp difference accepted as a pair. The mock stamps both identically. Check the Orbbec driver's actual offset on the robot (EC-06 / #19). |
| `require_depth` | true | false = colour (+ camera_info) only |
| `stats_period_s` | 30.0 | Log the counters every N s (and at shutdown); 0 = only at shutdown |

## Pairing rule

A colour frame is decided only once a depth frame with a stamp ≥ its own has arrived. Each
stream's stamps increase, so no closer depth frame can come after that. Pairing on arrival took the
previous depth frame whenever the exact partner was a few ms late (seen with timer jitter, 14.5 ms
skew).

Counters (in the stats line):
- `unmatched`: a due colour frame had no depth frame within the skew;
- `not_due`: a frame was dropped by the rate limit;
- `stamp_reset`: stamps went backwards (bag restart), so the limit started again.

## Replay

The bag holds `/capture/*`. To feed the frames to nodes that expect the camera topics:

```bash
ros2 bag play <bag> --remap /capture/color/image_raw:=/camera/color/image_raw \
  /capture/depth/image_raw:=/camera/depth/image_raw /capture/color/camera_info:=/camera/color/camera_info
```

## Tests

`colcon test --packages-select numbat_capture`:
- `test_core.py`: stamp parsing, pairing, rate limit, skew, restarts;
- `test_node.py`: the mock camera at 30 Hz through the node.

The bag-preset options are covered by `tools/tests/test_lab_up_and_bags.py`.
