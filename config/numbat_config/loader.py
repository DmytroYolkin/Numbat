"""Load and validate the Numbat config files (objects, arena, robot, models).

Validation has three layers; all errors are collected and raised together:
  1. JSON Schema per file (types, ranges, required keys, no unknown keys).
  2. Semantic checks inside one file (unique IDs and tags, min <= max, ...).
  3. Cross-file checks (every class box has a station, weights within the arm limit).

"TBD" marks a value that is not decided or measured yet. It is accepted wherever the
schema allows it and listed by ``NumbatConfig.tbd_paths()``; code that needs the value
calls ``NumbatConfig.require()`` and fails clearly instead of guessing.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

TBD = "TBD"
CONFIG_FILES: tuple[str, ...] = ("objects", "arena", "robot", "models", "specimens")
ENV_CONFIG_DIR = "NUMBAT_CONFIG_DIR"
_SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"


class ConfigError(ValueError):
    """One or more config files are missing or invalid. ``errors`` lists every problem."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        lines = "\n".join(f"  - {e}" for e in self.errors)
        super().__init__(f"Invalid Numbat config ({len(self.errors)} problem(s)):\n{lines}")


def is_tbd(value: Any) -> bool:
    return isinstance(value, str) and value == TBD


def _num(value: Any) -> bool:
    """True for a real number (not bool, not TBD)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# --------------------------------------------------------------------------- paths


def default_config_dir() -> Path:
    """$NUMBAT_CONFIG_DIR, else the repo's config/ folder next to this package."""
    env = os.environ.get(ENV_CONFIG_DIR)
    if env:
        return Path(env)
    repo_config = Path(__file__).resolve().parent.parent
    if (repo_config / "objects.yaml").is_file():
        return repo_config
    raise ConfigError([f"No config directory found: set {ENV_CONFIG_DIR} to the folder with objects.yaml"])


def _path_str(parts: Any) -> str:
    out = ""
    for p in parts:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out or "<root>"


# --------------------------------------------------------------------------- schema


@lru_cache(maxsize=None)
def load_schema(name: str) -> dict:
    """Schema of one config file, with the shared $defs of common.schema.json merged in."""
    common = json.loads((_SCHEMA_DIR / "common.schema.json").read_text(encoding="utf-8"))["$defs"]
    schema = json.loads((_SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))
    own = schema.get("$defs", {})
    clash = set(own) & set(common)
    if clash:  # pragma: no cover - guards schema authoring mistakes
        raise RuntimeError(f"{name}.schema.json redefines shared $defs: {sorted(clash)}")
    schema["$defs"] = {**common, **own}
    Draft202012Validator.check_schema(schema)
    return schema


def _is_tbd_branch(sub: dict) -> bool:
    return sub == {"$ref": "#/$defs/tbd"} or sub == {"const": TBD}


def _schema_message(err: ValidationError) -> str:
    """Readable message; for 'number or TBD' fields, explain the allowed values."""
    if err.validator == "anyOf" and any(_is_tbd_branch(s) for s in err.validator_value):
        real = [c for c in err.context if not (c.validator == "const" and c.validator_value == TBD)]
        detail = min(real, key=lambda c: len(c.message)).message if real else err.message
        return f"{detail} (or \"TBD\" if not decided/measured yet)"
    if err.validator == "additionalProperties":
        return f"{err.message} (unknown key: typo, or extend the schema)"
    return err.message


def schema_errors(name: str, data: Any) -> list[str]:
    validator = Draft202012Validator(load_schema(name))
    errs = sorted(validator.iter_errors(data), key=lambda e: (list(map(str, e.absolute_path)), e.message))
    return [f"{name}.yaml: {_path_str(e.absolute_path)}: {_schema_message(e)}" for e in errs]


# --------------------------------------------------------------------------- semantic checks


def _duplicates(values: list[Any]) -> list[Any]:
    seen, dups = set(), []
    for v in values:
        if v in seen and v not in dups:
            dups.append(v)
        seen.add(v)
    return dups


def _check_range(errors: list[str], where: str, rng: Any) -> None:
    if isinstance(rng, dict) and _num(rng.get("min")) and _num(rng.get("max")) and rng["min"] > rng["max"]:
        errors.append(f"{where}: min {rng['min']} is greater than max {rng['max']}")


def _check_objects(d: dict) -> list[str]:
    e: list[str] = []
    classes = d["classes"]
    for key in ("id", "name", "yolo_class_index", "box"):
        for dup in _duplicates([c[key] for c in classes]):
            e.append(f"objects.yaml: classes: duplicate {key} {dup!r}")
    indices = sorted(c["yolo_class_index"] for c in classes)
    if len(set(indices)) == len(indices) and indices != list(range(len(indices))):
        e.append(f"objects.yaml: classes: yolo_class_index must be 0..{len(indices) - 1} without gaps, got {indices}")

    owner: dict[str, str] = {}
    for i, c in enumerate(classes):
        where = f"objects.yaml: classes[{i}] ({c['name']})"
        for dim, rng in c["size_mm"].items():
            _check_range(e, f"{where}.size_mm.{dim}", rng)
        if f"box {c['box']}" not in c["place_instruction"]:
            e.append(f"{where}.place_instruction: must name 'box {c['box']}', got {c['place_instruction']!r}")
        terms = {c["name"].replace("_", " ")} | {s.strip().lower() for s in c["synonyms"]}
        for term in sorted(terms):
            if term in owner and owner[term] != c["name"]:
                e.append(f"{where}.synonyms: {term!r} is also used by class {owner[term]!r}")
            owner.setdefault(term, c["name"])
    return e


def _check_arena(d: dict) -> list[str]:
    e: list[str] = []
    _check_range(e, "arena.yaml: walls.inner_walls_count", d["walls"]["inner_walls_count"])
    stations = d["stations"]
    for key in ("name", "frame"):
        for dup in _duplicates([s[key] for s in stations]):
            e.append(f"arena.yaml: stations: duplicate {key} {dup!r}")
    for dup in _duplicates([s["tag_id"] for s in stations if not is_tbd(s["tag_id"])]):
        e.append(f"arena.yaml: stations: AprilTag ID {dup} used by more than one station")
    if not any(s["name"] == "home" for s in stations):
        e.append("arena.yaml: stations: a 'home' station is required")
    for i, s in enumerate(stations):
        if s["name"].startswith("box_"):
            expected = int(s["name"].split("_")[1])
            if s.get("box") != expected:
                e.append(f"arena.yaml: stations[{i}] ({s['name']}): box must be {expected}, got {s.get('box')!r}")
        elif "box" in s:
            e.append(f"arena.yaml: stations[{i}] ({s['name']}): only box_<n> stations have a box number")
    for dup in _duplicates([m["id"] for m in d["floor_marks"]]):
        e.append(f"arena.yaml: floor_marks: duplicate id {dup}")
    poly = d.get("floor_polygon_m", TBD)
    if not is_tbd(poly) and _polygon_area([list(p) for p in poly]) <= 0:
        e.append("arena.yaml: floor_polygon_m: the corners enclose no area")
    return e


def _polygon_area(points: list[list[float]]) -> float:
    return 0.5 * abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])))


def _check_robot(d: dict) -> list[str]:
    e: list[str] = []
    base, arm, timing, sensors = d["base"], d["arm"], d["timing"], d["sensors"]

    if base["max_linear_speed_mps"] > base["top_speed_mps"]:
        e.append("robot.yaml: base.max_linear_speed_mps is above top_speed_mps")
    lab = base["lab_safety_layer"]
    for key in ("max_linear_speed_mps", "max_angular_speed_radps"):
        if _num(base[key]) and _num(lab[key]) and base[key] > lab[key]:
            e.append(f"robot.yaml: base.{key} {base[key]} is above the lab safety layer limit {lab[key]}")

    if arm["max_object_weight_g"] >= arm["payload_incl_gripper_g"]:
        e.append("robot.yaml: arm.max_object_weight_g must be below payload_incl_gripper_g (payload includes the gripper)")
    limits = arm["joint_limits_deg"]
    if len(limits) != arm["dof"]:
        e.append(f"robot.yaml: arm.joint_limits_deg has {len(limits)} joints, dof is {arm['dof']}")
    for dup in _duplicates([j["joint"] for j in limits]):
        e.append(f"robot.yaml: arm.joint_limits_deg: duplicate joint {dup!r}")
    for i, j in enumerate(limits):
        if j["min"] >= j["max"]:
            e.append(f"robot.yaml: arm.joint_limits_deg[{i}] ({j['joint']}): min {j['min']} must be below max {j['max']}")
    carry = arm["carry_pose_deg"]
    if isinstance(carry, list):
        if len(carry) != arm["dof"]:
            e.append(f"robot.yaml: arm.carry_pose_deg has {len(carry)} angles, dof is {arm['dof']}")
        for i, (angle, j) in enumerate(zip(carry, limits)):
            if not j["min"] <= angle <= j["max"]:
                e.append(f"robot.yaml: arm.carry_pose_deg[{i}] = {angle} is outside {j['joint']} limits [{j['min']}, {j['max']}]")
    box = arm["workspace_box_m"]
    for axis in "xyz":
        lo, hi = box["min"][axis], box["max"][axis]
        if _num(lo) and _num(hi) and lo >= hi:
            e.append(f"robot.yaml: arm.workspace_box_m: min.{axis} {lo} must be below max.{axis} {hi}")
    poly = arm["pick_zone_polygon_m"]
    if isinstance(poly, list) and len(poly) >= 3 and _polygon_area(poly) <= 0:
        e.append("robot.yaml: arm.pick_zone_polygon_m has zero area (points on one line)")

    kin = arm.get("kinematics")
    if kin is not None and len(kin["dh"]) != arm["dof"]:
        e.append(f"robot.yaml: arm.kinematics.dh has {len(kin['dh'])} rows, dof is {arm['dof']}")

    for name in ("depth", "lidar"):
        s = sensors[name]
        if s["min_range_m"] >= s["max_range_m"]:
            e.append(f"robot.yaml: sensors.{name}: min_range_m must be below max_range_m")
    _check_range(e, "robot.yaml: sensors.lidar.rate_hz", sensors["lidar"]["rate_hz"])

    if timing["image_age_p95_max_ms"] > timing["image_age_reject_ms"]:
        e.append("robot.yaml: timing.image_age_p95_max_ms must not exceed image_age_reject_ms")
    return e


def _check_models(d: dict) -> list[str]:
    e: list[str] = []
    for family in ("perception", "speech", "vla"):
        fam = d[family]
        names = [c["name"] for c in fam["candidates"]]
        for dup in _duplicates(names):
            e.append(f"models.yaml: {family}.candidates: duplicate name {dup!r}")
        if not any(c["role"] == "baseline" for c in fam["candidates"]):
            e.append(f"models.yaml: {family}.candidates: one candidate needs role 'baseline'")
        for key in ("selected", "default"):
            value = fam.get(key)
            if value is not None and not is_tbd(value) and value not in names:
                e.append(f"models.yaml: {family}.{key}: {value!r} is not one of the candidates {names}")
    for key in ("min_pick_success", "min_place_success"):
        rate = d["vla"]["selection"][key]
        if rate["successes"] > rate["trials"]:
            e.append(f"models.yaml: vla.selection.{key}: successes {rate['successes']} > trials {rate['trials']}")
    return e


def _check_specimens(d: dict) -> list[str]:
    e: list[str] = []
    for dup in _duplicates([s["id"] for s in d["specimens"]]):
        e.append(f"specimens.yaml: specimens: duplicate id {dup!r}")
    for i, s in enumerate(d["specimens"]):
        where = f"specimens.yaml: specimens[{i}] ({s['id']})"
        if not s["weight_below_70g"]:
            e.append(f"{where}.weight_below_70g must be true (all specimens ≤ 70 g)")
        if _num(s["weight_g"]) and s["weight_g"] > 70:
            e.append(f"{where}.weight_g {s['weight_g']} exceeds 70 g limit")
    return e


FILE_CHECKS: dict[str, Callable[[dict], list[str]]] = {
    "objects": _check_objects,
    "arena": _check_arena,
    "robot": _check_robot,
    "models": _check_models,
    "specimens": _check_specimens,
}


def _check_dim_in_range(e: list[str], where: str, val: float, rng: dict) -> None:
    if _num(rng.get("min")) and val < rng["min"]:
        e.append(f"{where} {val} is below objects.yaml minimum {rng['min']}")
    if _num(rng.get("max")):
        if rng.get("max_exclusive"):
            if val >= rng["max"]:
                e.append(f"{where} {val} must be strictly below objects.yaml maximum {rng['max']}")
        elif val > rng["max"]:
            e.append(f"{where} {val} exceeds objects.yaml maximum {rng['max']}")


def _cross_checks(data: dict[str, dict]) -> list[str]:
    e: list[str] = []
    stations = {s["box"]: s["name"] for s in data["arena"]["stations"] if "box" in s}
    class_boxes = {c["box"]: c["name"] for c in data["objects"]["classes"]}
    for box, cls in sorted(class_boxes.items()):
        if box not in stations:
            e.append(f"objects.yaml + arena.yaml: class {cls!r} goes to box {box}, but arena.yaml has no station box_{box}")
    for box, name in sorted(stations.items()):
        if box not in class_boxes:
            e.append(f"objects.yaml + arena.yaml: station {name!r} has no class in objects.yaml")
    class_names = {c["name"] for c in data["objects"]["classes"]}
    for cls in data["models"]["perception"].get("detection_range_m", {}):
        if cls not in class_names:
            e.append(f"models.yaml + objects.yaml: perception.detection_range_m has unknown class {cls!r}")
    limit = data["robot"]["arm"]["max_object_weight_g"]
    for c in data["objects"]["classes"]:
        if c["max_weight_g"] > limit:
            e.append(f"objects.yaml + robot.yaml: class {c['name']!r} max_weight_g {c['max_weight_g']} "
                     f"is above arm.max_object_weight_g {limit}")

    obj_ver = data["objects"]["spec_version"]
    spec_ver = data["specimens"]["spec_version"]
    if obj_ver != spec_ver:
        e.append(f"specimens.yaml + objects.yaml: spec_version {spec_ver} != objects.yaml spec_version {obj_ver}")

    by_class = {c["name"]: c for c in data["objects"]["classes"]}
    counts: dict[str, int] = {name: 0 for name in by_class}
    for i, s in enumerate(data["specimens"]["specimens"]):
        where = f"specimens.yaml: specimens[{i}] ({s['id']})"
        cls = s["class"]
        if cls not in by_class:
            e.append(f"{where}: unknown class {cls!r}")
            continue
        counts[cls] += 1
        cls_def = by_class[cls]
        if _num(s["weight_g"]):
            if s["weight_g"] > cls_def["max_weight_g"]:
                e.append(f"{where}: weight_g {s['weight_g']} exceeds class {cls!r} max_weight_g {cls_def['max_weight_g']}")
            if s["weight_g"] > limit:
                e.append(f"{where}: weight_g {s['weight_g']} exceeds arm.max_object_weight_g {limit}")
        size = s["size_mm"]
        spec_ranges = cls_def["size_mm"]
        for dim in ("length", "diameter", "height", "longest_side"):
            if dim in size and dim in spec_ranges:
                _check_dim_in_range(e, f"{where}.size_mm.{dim}", size[dim], spec_ranges[dim])
        for prefix in ("handle_width", "width"):
            if prefix in spec_ranges:
                for suffix in ("min", "max"):
                    key = f"{prefix}_{suffix}"
                    if key in size:
                        _check_dim_in_range(e, f"{where}.size_mm.{key}", size[key], spec_ranges[prefix])
    min_req = data["objects"]["scene"]["min_specimens_per_class"]
    for c in data["objects"]["classes"]:
        if not c["optional"] and counts[c["name"]] < min_req:
            e.append(f"specimens.yaml + objects.yaml: class {c['name']!r} has {counts[c['name']]} specimens, "
                     f"below scene.min_specimens_per_class {min_req}")
    return e


# --------------------------------------------------------------------------- loading


def _read_yaml(name: str, config_dir: Path) -> tuple[Any, list[str]]:
    path = config_dir / f"{name}.yaml"
    if not path.is_file():
        return None, [f"{name}.yaml: file not found in {config_dir}"]
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")), []
    except yaml.YAMLError as exc:
        return None, [f"{name}.yaml: YAML syntax error: {exc}"]


def validate_data(name: str, data: Any) -> list[str]:
    """Schema + single-file semantic errors for one parsed config file."""
    errors = schema_errors(name, data)
    if not errors:  # semantic checks assume the schema shape
        errors = FILE_CHECKS[name](data)
    return errors


def load_file(name: str, config_dir: Path | str | None = None) -> dict:
    """Load and validate one config file (no cross-file checks)."""
    if name not in CONFIG_FILES:
        raise ValueError(f"Unknown config file {name!r}; expected one of {CONFIG_FILES}")
    config_dir = Path(config_dir) if config_dir else default_config_dir()
    data, errors = _read_yaml(name, config_dir)
    if not errors:
        errors = validate_data(name, data)
    if errors:
        raise ConfigError(errors)
    return data


@dataclass(frozen=True)
class NumbatConfig:
    """All validated config data as plain dicts, plus lookup helpers."""

    config_dir: Path
    objects: dict
    arena: dict
    robot: dict
    models: dict
    specimens: dict
    _by_file: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_file", {n: getattr(self, n) for n in CONFIG_FILES})

    # objects
    @property
    def classes(self) -> list[dict]:
        return self.objects["classes"]

    @property
    def class_names(self) -> list[str]:
        return [c["name"] for c in self.classes]

    def object_class(self, name: str) -> dict:
        for c in self.classes:
            if c["name"] == name:
                return c
        raise KeyError(f"Unknown object class {name!r}; known: {self.class_names}")

    def class_for_term(self, term: str) -> str | None:
        """Class name for a spoken term (class name with spaces, or a synonym), case-insensitive."""
        t = " ".join(term.lower().split())
        for c in self.classes:
            if t == c["name"].replace("_", " ") or t in (s.lower() for s in c["synonyms"]):
                return c["name"]
        return None

    # arena
    def station(self, name: str) -> dict:
        for s in self.arena["stations"]:
            if s["name"] == name:
                return s
        raise KeyError(f"Unknown station {name!r}")

    def box_station(self, class_name: str) -> dict:
        return self.station(f"box_{self.object_class(class_name)['box']}")

    # specimens
    @property
    def specimen_list(self) -> list[dict]:
        return self.specimens["specimens"]

    def specimen(self, specimen_id: str) -> dict:
        for s in self.specimen_list:
            if s["id"] == specimen_id:
                return s
        raise KeyError(f"Unknown specimen {specimen_id!r}")

    def specimens_for_class(self, class_name: str) -> list[dict]:
        return [s for s in self.specimen_list if s["class"] == class_name]

    # TBD handling
    def tbd_paths(self) -> list[str]:
        """Every value still marked TBD, as 'file.yaml: path'."""
        return [f"{name}.yaml: {_path_str(p)}" for name in CONFIG_FILES for p in _walk_tbd(self._by_file[name], [])]

    def require(self, file: str, *path: str | int) -> Any:
        """Value at path; raises ConfigError if it (or anything inside it) is still TBD."""
        value: Any = self._by_file[file]
        for key in path:
            value = value[key]
        missing = list(_walk_tbd(value, list(path)))
        if missing:
            listed = ", ".join(f"{file}.yaml: {_path_str(p)}" for p in missing)
            raise ConfigError([f"Value needed but still TBD: {listed}"])
        return value


def _walk_tbd(value: Any, path: list) -> Iterator[list]:
    if is_tbd(value):
        yield path
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _walk_tbd(v, path + [k])
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk_tbd(v, path + [i])


def load_config(config_dir: Path | str | None = None) -> NumbatConfig:
    """Load all four files; raise ConfigError listing every problem across all files."""
    config_dir = Path(config_dir) if config_dir else default_config_dir()
    data: dict[str, Any] = {}
    errors: list[str] = []
    for name in CONFIG_FILES:
        parsed, read_errors = _read_yaml(name, config_dir)
        file_errors = read_errors or validate_data(name, parsed)
        errors += file_errors
        if not file_errors:
            data[name] = parsed
    if not errors:
        errors = _cross_checks(data)
    if errors:
        raise ConfigError(errors)
    return NumbatConfig(config_dir=config_dir, **data)
