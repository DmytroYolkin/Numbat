"""Tests for numbat_config: the repo config is valid, invalid values fail clearly, values match context/01."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from numbat_config import CONFIG_FILES, ConfigError, load_config, load_file
from numbat_config.__main__ import main as cli_main

REPO_CONFIG = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg_dir(tmp_path: Path) -> Path:
    for name in CONFIG_FILES:
        shutil.copy(REPO_CONFIG / f"{name}.yaml", tmp_path / f"{name}.yaml")
    return tmp_path


def mutate(cfg_dir: Path, name: str, change: Callable[[dict], Any]) -> None:
    path = cfg_dir / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def errors_for(cfg_dir: Path) -> list[str]:
    with pytest.raises(ConfigError) as exc:
        load_config(cfg_dir)
    return exc.value.errors


def assert_error(cfg_dir: Path, *fragments: str) -> None:
    errors = errors_for(cfg_dir)
    joined = "\n".join(errors)
    for fragment in fragments:
        assert fragment in joined, f"{fragment!r} not in:\n{joined}"


# ----------------------------------------------------------------------------- valid


def test_repo_config_is_valid():
    cfg = load_config(REPO_CONFIG)
    assert cfg.class_names == ["screwdriver", "eraser", "glue_stick", "small_block"]


def test_objects_spec_v2_frozen():
    cfg = load_config(REPO_CONFIG)
    assert cfg.objects["spec_version"] == 2
    assert not any(p.startswith("objects.yaml:") for p in cfg.tbd_paths())
    assert len(cfg.specimen_list) == 18  # DEC-019: 4 per core class + 6 small blocks
    assert cfg.specimen("glue_stick_01")["brand"] == "BISON"
    assert len(cfg.specimens_for_class("eraser")) == 4
    for cls in ("screwdriver", "eraser", "glue_stick"):  # DEC-019: 2 train / 1 val / 1 test per core class
        splits = sorted(s["split"] for s in cfg.specimens_for_class(cls))
        assert splits == ["test", "train", "train", "val"], (cls, splits)


@pytest.mark.parametrize("name", CONFIG_FILES)
def test_each_file_loads_alone(name):
    assert load_file(name, REPO_CONFIG)["schema_version"] == 1


def test_env_var_selects_config_dir(cfg_dir, monkeypatch):
    monkeypatch.setenv("NUMBAT_CONFIG_DIR", str(cfg_dir))
    assert load_config().config_dir == cfg_dir


def test_helpers():
    cfg = load_config(REPO_CONFIG)
    assert cfg.object_class("eraser")["box"] == 2
    assert cfg.box_station("glue_stick")["name"] == "box_3"
    assert cfg.class_for_term("Glue Stick") == "glue_stick"
    assert cfg.class_for_term("screwdrivers") == "screwdriver"
    assert cfg.class_for_term("hammer") is None
    with pytest.raises(KeyError):
        cfg.object_class("hammer")


def test_tbd_listed_and_required_values_fail():
    cfg = load_config(REPO_CONFIG)
    assert "robot.yaml: base.max_angular_speed_radps" in cfg.tbd_paths()
    assert "arena.yaml: stations[0].tag_id" in cfg.tbd_paths()
    with pytest.raises(ConfigError, match="still TBD: robot.yaml: base.max_angular_speed_radps"):
        cfg.require("robot", "base", "max_angular_speed_radps")
    assert cfg.require("robot", "base", "max_linear_speed_mps") == 0.3


def test_tbd_value_filled_in_is_accepted(cfg_dir):
    def fill(d):
        for i, s in enumerate(d["stations"]):
            s["tag_id"] = i
            s["pose"] = {"x_m": 0.5 + i, "y_m": 0.2, "yaw_deg": 90}
        d["apriltag"] = {"family": "tag36h11", "size_m": 0.08, "mount_height_m": 0.12}

    mutate(cfg_dir, "arena", fill)
    cfg = load_config(cfg_dir)
    assert cfg.station("box_2")["tag_id"] == 2


def test_cli(cfg_dir, capsys):
    assert cli_main(["--dir", str(cfg_dir), "--tbd"]) == 0
    assert "TBD  robot.yaml: base.max_angular_speed_radps" in capsys.readouterr().out
    mutate(cfg_dir, "robot", lambda d: d["base"].update(max_linear_speed_mps=0.5))
    assert cli_main(["--dir", str(cfg_dir)]) == 1
    assert "max_linear_speed_mps" in capsys.readouterr().err


# ----------------------------------------------------------------------------- invalid: files


def test_missing_file(cfg_dir):
    (cfg_dir / "models.yaml").unlink()
    assert_error(cfg_dir, "models.yaml: file not found")


def test_yaml_syntax_error(cfg_dir):
    (cfg_dir / "arena.yaml").write_text("size_m: {x: 4.0\n", encoding="utf-8")
    assert_error(cfg_dir, "arena.yaml: YAML syntax error")


def test_all_errors_reported_together(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][0].update(max_weight_g=80))
    mutate(cfg_dir, "robot", lambda d: d["base"].update(max_linear_speed_mps=0.5))
    errors = errors_for(cfg_dir)
    assert any(e.startswith("objects.yaml") for e in errors)
    assert any(e.startswith("robot.yaml") for e in errors)


def test_unknown_key_is_rejected(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["timing"].update(image_age_reject_msec=500))
    assert_error(cfg_dir, "robot.yaml: timing:", "image_age_reject_msec", "unknown key")


# ----------------------------------------------------------------------------- invalid: objects.yaml


def test_object_weight_above_70g(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][0].update(max_weight_g=80))
    assert_error(cfg_dir, "objects.yaml: classes[0].max_weight_g: 80 is greater than the maximum of 70")


def test_duplicate_yolo_class_index(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][1].update(yolo_class_index=0))
    assert_error(cfg_dir, "duplicate yolo_class_index 0")


def test_yolo_class_index_gap(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][3].update(yolo_class_index=7))
    assert_error(cfg_dir, "yolo_class_index must be 0..3 without gaps")


def test_two_classes_same_box(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][1].update(box=1, place_instruction="put the eraser in box 1"))
    assert_error(cfg_dir, "duplicate box 1")


def test_place_instruction_names_wrong_box(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][1].update(place_instruction="put the eraser in box 3"))
    assert_error(cfg_dir, "place_instruction: must name 'box 2'")


def test_synonym_shared_by_two_classes(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][1]["synonyms"].append("Screwdriver"))
    assert_error(cfg_dir, "'screwdriver' is also used by class")


def test_size_range_min_above_max(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][0]["size_mm"].update(length={"min": 120, "max": 70}))
    assert_error(cfg_dir, "size_mm.length: min 120 is greater than max 70")


def test_class_name_must_be_snake_case(cfg_dir):
    mutate(cfg_dir, "objects", lambda d: d["classes"][2].update(name="Glue Stick"))
    assert_error(cfg_dir, "objects.yaml: classes[2].name")


# ----------------------------------------------------------------------------- invalid: arena.yaml


def test_duplicate_tag_ids(cfg_dir):
    def dup(d):
        d["stations"][1]["tag_id"] = 3
        d["stations"][2]["tag_id"] = 3

    mutate(cfg_dir, "arena", dup)
    assert_error(cfg_dir, "AprilTag ID 3 used by more than one station")


def test_home_station_required(cfg_dir):
    mutate(cfg_dir, "arena", lambda d: d.update(stations=d["stations"][1:]))
    assert_error(cfg_dir, "a 'home' station is required")


def test_station_box_number_matches_name(cfg_dir):
    mutate(cfg_dir, "arena", lambda d: d["stations"][1].update(box=3))
    assert_error(cfg_dir, "stations[1] (box_1): box must be 1")


def test_non_numeric_pose_mentions_tbd(cfg_dir):
    mutate(cfg_dir, "arena", lambda d: d["stations"][0]["pose"].update(x_m="near the door"))
    assert_error(cfg_dir, "arena.yaml: stations[0].pose.x_m:", 'or "TBD"')


def test_negative_tag_size(cfg_dir):
    mutate(cfg_dir, "arena", lambda d: d["apriltag"].update(size_m=-0.08))
    assert_error(cfg_dir, "arena.yaml: apriltag.size_m: -0.08 is less than or equal to the minimum of 0")


def test_arena_is_3x3_with_tolerance():
    a = load_config().arena
    assert a["size_m"] == {"x": 3.0, "y": 3.0}
    assert a["size_tolerance_m"] == pytest.approx(0.05)


def test_floor_polygon_accepts_corners(cfg_dir):
    mutate(cfg_dir, "arena", lambda d: d.update(floor_polygon_m=[[0, 0], [3, 0], [3, 3], [0, 3]]))
    assert load_config(cfg_dir).arena["floor_polygon_m"][2] == [3, 3]


def test_floor_polygon_without_area(cfg_dir):
    mutate(cfg_dir, "arena", lambda d: d.update(floor_polygon_m=[[0, 0], [1, 1], [2, 2]]))
    assert_error(cfg_dir, "arena.yaml: floor_polygon_m: the corners enclose no area")


def test_floor_polygon_needs_xy_pairs(cfg_dir):
    mutate(cfg_dir, "arena", lambda d: d.update(floor_polygon_m=[[0, 0, 0], [3, 0], [3, 3]]))
    assert_error(cfg_dir, "arena.yaml: floor_polygon_m")


# ----------------------------------------------------------------------------- invalid: robot.yaml


def test_speed_cap_above_03(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["base"].update(max_linear_speed_mps=0.5))
    assert_error(cfg_dir, "robot.yaml: base.max_linear_speed_mps: 0.5 is greater than the maximum of 0.3")


def test_joint_limit_min_above_max(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["arm"]["joint_limits_deg"][2].update(min=100, max=-100))
    assert_error(cfg_dir, "joint_limits_deg[2] (J3): min 100 must be below max -100")


def test_joint_count_matches_dof(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["arm"]["joint_limits_deg"].pop())
    assert_error(cfg_dir, "joint_limits_deg has 5 joints, dof is 6")


def test_image_age_order(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["timing"].update(image_age_p95_max_ms=600))
    assert_error(cfg_dir, "image_age_p95_max_ms must not exceed image_age_reject_ms")


def test_carry_pose_outside_joint_limits(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["arm"].update(carry_pose_deg=[0, 0, 0, 0, 170, 0]))
    assert_error(cfg_dir, "carry_pose_deg[4] = 170 is outside J5 limits")


def test_pick_zone_polygon_needs_three_points(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["arm"].update(pick_zone_polygon_m=[[0.1, 0.0], [0.2, 0.0]]))
    assert_error(cfg_dir, "robot.yaml: arm.pick_zone_polygon_m")


def test_pick_zone_polygon_zero_area(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["arm"].update(pick_zone_polygon_m=[[0.1, 0], [0.2, 0], [0.3, 0]]))
    assert_error(cfg_dir, "pick_zone_polygon_m has zero area")


def test_workspace_box_min_below_max(cfg_dir):
    def box(d):
        d["arm"]["workspace_box_m"] = {"min": {"x": 0.3, "y": -0.2, "z": 0.0}, "max": {"x": 0.1, "y": 0.2, "z": 0.3}}

    mutate(cfg_dir, "robot", box)
    assert_error(cfg_dir, "workspace_box_m: min.x 0.3 must be below max.x 0.1")


# ----------------------------------------------------------------------------- invalid: models.yaml


def test_selected_model_must_be_candidate(cfg_dir):
    mutate(cfg_dir, "models", lambda d: d["perception"].update(selected="yolov8n-seg"))
    assert_error(cfg_dir, "perception.selected: 'yolov8n-seg' is not one of the candidates")


def test_duplicate_candidate(cfg_dir):
    mutate(cfg_dir, "models", lambda d: d["speech"]["candidates"].append({"name": "tiny.en", "role": "candidate"}))
    assert_error(cfg_dir, "speech.candidates: duplicate name 'tiny.en'")


def test_unknown_role(cfg_dir):
    mutate(cfg_dir, "models", lambda d: d["vla"]["candidates"][0].update(role="favourite"))
    assert_error(cfg_dir, "models.yaml: vla.candidates[0].role")


def test_new_candidate_added_by_config(cfg_dir):
    new = {"name": "yolo11m-seg", "role": "optional", "weights": "yolo11m-seg.pt", "params_m": "TBD"}
    mutate(cfg_dir, "models", lambda d: d["perception"]["candidates"].append(new))
    names = [c["name"] for c in load_config(cfg_dir).models["perception"]["candidates"]]
    assert "yolo11m-seg" in names


# ----------------------------------------------------------------------------- invalid: cross-file


def test_class_box_without_station(cfg_dir):
    mutate(cfg_dir, "arena", lambda d: d.update(stations=[s for s in d["stations"] if s["name"] != "box_4"]))
    assert_error(cfg_dir, "class 'small_block' goes to box 4, but arena.yaml has no station box_4")


def test_class_weight_above_robot_limit(cfg_dir):
    mutate(cfg_dir, "robot", lambda d: d["arm"].update(max_object_weight_g=50))
    assert_error(cfg_dir, "class 'screwdriver' max_weight_g 70 is above arm.max_object_weight_g 50")


# ----------------------------------------------------------------------------- values match context/01


def test_values_match_context():
    cfg = load_config(REPO_CONFIG)
    o, a, r, m = cfg.objects, cfg.arena, cfg.robot, cfg.models
    # §2 objects
    assert {c["name"]: c["box"] for c in o["classes"]} == {"screwdriver": 1, "eraser": 2, "glue_stick": 3, "small_block": 4}
    assert all(c["max_weight_g"] == 70 for c in o["classes"])
    assert cfg.object_class("screwdriver")["size_mm"]["length"] == {"min": 152, "max": 196}
    assert cfg.object_class("glue_stick")["size_mm"]["diameter"] == {"min": 25, "max": 29}
    assert cfg.object_class("small_block")["size_mm"]["longest_side"] == {"max": 40, "max_exclusive": True}
    assert cfg.object_class("small_block")["optional"] is True
    assert o["scene"] == {"max_objects_per_run": 12, "max_overlap_pct": 25, "min_specimens_per_class": 4}
    # §4.2 arena
    assert a["size_m"] == {"x": 3.0, "y": 3.0}  # DEC-021 (was 4 × 4 m)
    assert a["walls"]["min_corridor_width_m"] == 0.80
    assert len(a["floor_marks"]) == 10
    # §5 hardware, §11.2 safety, §8.3 timing, SYS-01, CTL-01
    assert r["base"]["max_linear_speed_mps"] == 0.3
    assert r["arm"]["reach_mm"] == 280 and r["arm"]["payload_incl_gripper_g"] == 250
    assert [(j["min"], j["max"]) for j in r["arm"]["joint_limits_deg"]] == [(-165, 165)] * 5 + [(-179, 179)]
    assert r["arm"]["serial"]["baud"] == 115200
    assert r["sensors"]["depth"]["min_range_m"] == 0.3 and r["sensors"]["depth"]["max_range_m"] == 3.0
    assert r["timing"] == {"control_loop_hz": 20, "min_free_ram_gb": 1.0, "image_age_p95_max_ms": 200,
                           "image_age_reject_ms": 500, "contact_loss_pause_s": 3.0, "pause_stop_max_s": 1.0}
    assert r["navigation"]["docking_tolerance"] == {"position_m": 0.02, "yaw_deg": 3}
    # §8 models
    assert [c["name"] for c in m["perception"]["candidates"]][:2] == ["yolo11n-seg", "yolo26n-seg"]
    assert [c["name"] for c in m["speech"]["candidates"]] == ["tiny.en", "base.en", "small.en"]
    assert [c["name"] for c in m["vla"]["candidates"]] == ["smolvla", "xvla"]
    assert m["vla"]["selection"]["min_pick_success"] == {"successes": 16, "trials": 20}


def test_detection_range_unknown_class(cfg_dir):
    mutate(cfg_dir, "models", lambda d: d["perception"]["detection_range_m"].update(stapler=1.0))
    assert_error(cfg_dir, "perception.detection_range_m has unknown class 'stapler'")


def test_detection_range_must_be_positive(cfg_dir):
    mutate(cfg_dir, "models", lambda d: d["perception"]["detection_range_m"].update(eraser=-1.0))
    assert errors_for(cfg_dir)


# ----------------------------------------------------------------------------- invalid: specimens.yaml (#13)


def test_specimen_duplicate_id(cfg_dir):
    mutate(cfg_dir, "specimens", lambda d: d["specimens"].append({**d["specimens"][0]}))
    assert_error(cfg_dir, "duplicate id 'screwdriver_01'")


def test_specimen_unknown_class(cfg_dir):
    mutate(cfg_dir, "specimens", lambda d: d["specimens"][0].update(**{"class": "hammer"}))
    assert_error(cfg_dir, "unknown class 'hammer'")


def test_specimen_weight_over_70g_rejected(cfg_dir):
    mutate(cfg_dir, "specimens", lambda d: d["specimens"][0].update(weight_g=75))
    assert_error(cfg_dir, "weight_g 75 exceeds 70 g limit")


def test_specimen_size_out_of_spec_rejected(cfg_dir):
    mutate(cfg_dir, "specimens", lambda d: d["specimens"][0]["size_mm"].update(length=250))
    assert_error(cfg_dir, "exceeds objects.yaml maximum 196")


def test_specimen_below_min_specimens_per_class_rejected(cfg_dir):
    mutate(cfg_dir, "specimens", lambda d: d.update(specimens=[s for s in d["specimens"] if s["id"] != "screwdriver_01"]))
    assert_error(cfg_dir, "below scene.min_specimens_per_class 4")
