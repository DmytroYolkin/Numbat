# config/

Validated data for objects, boxes, arena, robot limits and model candidates (DEC-010). A spec change is a config change, never a code change.

| File | Content | Filled by |
|---|---|---|
| [`objects.yaml`](objects.yaml) | Classes: id, name, YOLO index, box, size ranges (mm), max weight (g), grasp part, pick/place instructions, parser synonyms, optional flag | context/01 §2; updated to spec v2 by #13 |
| [`specimens.yaml`](specimens.yaml) | Purchased specimens (id, class, brand, colour, size, weight, split, photo) and collection box sizes | §2, §9.1; filled by #13 |
| [`arena.yaml`](arena.yaml) | Arena size, walls, station frames (home, boxes 1–4) with AprilTag IDs and poses, floor marks | §4.2; measured in #11 |
| [`robot.yaml`](robot.yaml) | Speed cap, arm reach/payload/joint limits, workspace box, pick-zone polygon, sensor ranges, timing limits | §5, §8.3, §11.2; EC-01/02 (#21) |
| [`models.yaml`](models.yaml) | YOLO-seg, Whisper and VLA candidates with roles and selection rules; tested detector distance per class (`perception.detection_range_m`, search lookout range) | §8; selected models set by #45, #53, #59/#83; detection ranges by #46 |

Units are in the key names (`_mm`, `_m`, `_g`, `_deg`, `_ms`, `_s`, `_hz`, `_mps`).
**`TBD`** marks a value that is not decided or measured yet. Never guess one: fill it in from a measurement or decision and link that report.

## Loader: `numbat_config`

```bash
pip install -e config            # PyYAML + jsonschema (Jazzy ships both: python3-yaml, python3-jsonschema)
python -m numbat_config --tbd    # validate all files, list TBD values; exit 1 with every problem listed
```

```python
from numbat_config import load_config
cfg = load_config()                       # $NUMBAT_CONFIG_DIR, else this folder
cfg.object_class("eraser")["box"]         # 2
cfg.class_for_term("glue sticks")         # "glue_stick"
cfg.require("robot", "arm", "pick_zone_polygon_m")   # ConfigError while still TBD
```

Validation = JSON Schema per file ([`numbat_config/schemas/`](numbat_config/schemas/)) + semantic checks (unique IDs, AprilTag IDs and synonyms, contiguous YOLO indices, min ≤ max, joint count = DOF, speed cap ≤ lab limit, instruction names the right box) + cross-file checks (every class box has a station, class weight ≤ arm limit). Unknown keys are rejected, so typos fail.

To add a file (e.g. `specimens.yaml` in #13): add `numbat_config/schemas/<name>.schema.json`, add the name to `CONFIG_FILES` and a check function to `FILE_CHECKS` in `loader.py`, and add tests.
