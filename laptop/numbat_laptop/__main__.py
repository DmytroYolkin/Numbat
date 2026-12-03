"""Inspect parser output locally; never publishes to a robot."""
import argparse
import json

from numbat_config import ConfigError

from .parser import CommandParser, ParseError


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("transcript")
    cli.add_argument("--task-id", default="")
    cli.add_argument("--source", choices=("voice", "text", "button"), default="text")
    cli.add_argument("--config-dir")
    args = cli.parse_args(argv)
    try:
        command = CommandParser(args.config_dir).parse(
            args.transcript, task_id=args.task_id, source=args.source,
        )
    except (ParseError, ConfigError) as error:
        print(json.dumps({"error": getattr(error, "code", "config"), "message": str(error)}))
        return 2
    print(json.dumps(command.to_dict()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
