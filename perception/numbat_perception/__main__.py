import argparse
from pathlib import Path

from .dataset import export_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline Numbat capture and reviewed annotation pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("manifest", type=Path)
    export.add_argument("coco", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--specimens", type=Path, default=Path("config/specimens.yaml"))
    export.add_argument("--config-dir", type=Path)
    export.add_argument("--allow-incomplete-splits", action="store_true", help="Fixture inspection only; not training readiness")
    extract = sub.add_parser("extract")
    extract.add_argument("bag", type=Path)
    extract.add_argument("output", type=Path)
    extract.add_argument("--session", required=True)
    extract.add_argument("--lighting", required=True)
    extract.add_argument("--specimen", action="append", default=[])
    extract.add_argument("--depth-is-aligned", action="store_true", required=True)
    extract.add_argument("--color-topic", default="/camera/color/image_raw")
    extract.add_argument("--depth-topic", default="/camera/depth/image_raw")
    extract.add_argument("--max-pair-skew-ms", type=float, default=0.0,
                         help="Opt into bounded one-to-one pairing (0–20 ms; default exact)")
    args = parser.parse_args(argv)
    if args.command == "export":
        result = export_dataset(args.manifest, args.coco, args.specimens, args.output, args.config_dir,
                                require_all=not args.allow_incomplete_splits)
    else:
        from .bags import extract_bag
        result = extract_bag(args.bag, args.output, session_id=args.session, specimen_ids=args.specimen,
                             lighting=args.lighting, depth_is_aligned=args.depth_is_aligned,
                             color_topic=args.color_topic, depth_topic=args.depth_topic,
                             max_pair_skew_ms=args.max_pair_skew_ms)
    print(f"Processed {len(result['frames'])} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
