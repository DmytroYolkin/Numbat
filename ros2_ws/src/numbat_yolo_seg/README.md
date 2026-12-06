# numbat_yolo_seg

ROS 2 perception node for instance segmentation (`#41`, `PER-02`, `SYS-01`).

## Interfaces

- **Subscribes:** `camera/color/image_raw` (`sensor_msgs/msg/Image`, `SENSOR` QoS)
- **Publishes:** `detections` (`numbat_interfaces/msg/DetectionArray`, `SENSOR` QoS)
  - `header.stamp` preserves the **capture stamp** of the source image.
  - Each `Detection` carries a class string from `config/objects.yaml`, score, pixel bounding box, and cropped `mono8` mask (`255` = object).
- **Service:** `yolo_seg/set_paused` (`std_srvs/srv/SetBool`)
  - Pausing stops inference/publishing immediately and calls `backend.unload()` (`unload_on_pause:=true`) to free GPU memory during VLA phases 4–5.

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `backend` | `mock` | `mock`, `onnx`, `pytorch`, or `tensorrt` |
| `model_name` | `""` | Overrides `config/models.yaml` (`perception.selected` / baseline) |
| `weights_path` | `""` | Path to `.onnx`, `.pt`, or `.engine` weights |
| `rate_hz` | `0.0` | `<= 0` uses `perception.rate_hz` from `config/models.yaml` (`10.0` Hz) |
| `conf_threshold` | `0.25` | Minimum confidence score |
| `start_paused` | `false` | Start in paused state |
| `unload_on_pause` | `true` | Unload backend weights/session when paused |

## Test

```bash
colcon test --packages-select numbat_yolo_seg
colcon test-result --verbose
```
