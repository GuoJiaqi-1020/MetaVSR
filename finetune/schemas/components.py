# Model component schema based on DOVE (https://github.com/zhengchen1999/DOVE/blob/main/finetune/schemas/components.py).
from typing import Any
from pydantic import BaseModel


class Components(BaseModel):
    pipeline_cls: Any = None
    tokenizer: Any = None
    text_encoder: Any = None
    vae: Any = None
    transformer: Any = None
    scheduler: Any = None
