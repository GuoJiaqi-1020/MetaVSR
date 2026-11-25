"""Validate an exported MetaVSR pipeline without training data or optimizer state."""

from finetune.config import parse_config


def main():
    args = parse_config("MetaVSR validation", val_only=True)
    if args is None:
        return
    from finetune.models.utils import get_model_cls

    get_model_cls(args.model_name, args.training_type)(args).fit()


if __name__ == "__main__":
    main()
