"""Load a portable YAML recipe, with explicit command-line overrides."""

import argparse
from pathlib import Path
from typing import Literal, get_origin, get_args
import yaml
from finetune.schemas import Args


def load_config(path, overrides=()):
    with open(path, encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError("A configuration must be a YAML mapping")
    for override in overrides:
        key, separator, value = override.partition("=")
        if not separator or key not in Args.model_fields:
            raise ValueError(
                f"Expected an existing configuration key=value, got {override!r}"
            )
        annotation = Args.model_fields[key].annotation
        is_string = annotation is str or (
            get_origin(annotation) is Literal
            and all(isinstance(x, str) for x in get_args(annotation))
        )
        values[key] = value if is_string else yaml.safe_load(value)
    return Args.model_validate(values)


def parse_config(description, *, val_only=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate and print the recipe without loading models",
    )
    options = parser.parse_args()
    config = load_config(options.config, options.set)
    if val_only is True and not config.val_only:
        parser.error("The validation recipe must set val_only: true")
    if val_only is False and config.val_only:
        parser.error("Use validate.py for standalone validation")
    if options.check:
        print(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False))
        return None
    return config
