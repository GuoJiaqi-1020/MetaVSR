"""Train MetaVSR using the released two-stage recipe."""

from finetune.config import parse_config


def main():
    args = parse_config("MetaVSR training")
    if args is None:
        return
    if args.val_only:
        raise ValueError("Use validate.py for standalone validation")
    from finetune.models.utils import get_model_cls

    get_model_cls(args.model_name, args.training_type)(args).fit()


if __name__ == "__main__":
    main()
