"""Registry of the two released full-fine-tuning stages."""

SUPPORTED_MODELS = {}


def register(model_name, training_type, trainer_cls):
    key = (model_name, training_type)
    if key in SUPPORTED_MODELS:
        raise ValueError(f"Duplicate trainer: {key}")
    SUPPORTED_MODELS[key] = trainer_cls


def get_model_cls(model_name, training_type="sft"):
    try:
        return SUPPORTED_MODELS[(model_name, training_type)]
    except KeyError as error:
        raise ValueError(f"Unknown trainer: {model_name}/{training_type}") from error
