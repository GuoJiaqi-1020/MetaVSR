# Optimizer setup adapted from DOVE (https://github.com/zhengchen1999/DOVE/blob/main/finetune/utils/optimizer_utils.py).
"""AdamW optimizer used by both training stages."""

import torch


def get_optimizer(
    params_to_optimize,
    optimizer_name="adamw",
    learning_rate=2e-5,
    beta1=0.9,
    beta2=0.95,
    epsilon=1e-8,
    weight_decay=1e-4,
    use_deepspeed=False,
):
    if optimizer_name != "adamw":
        raise ValueError("The released recipe uses AdamW")
    if use_deepspeed:
        from accelerate.utils import DummyOptim

        optimizer_class = DummyOptim
    else:
        optimizer_class = torch.optim.AdamW
    return optimizer_class(
        params_to_optimize,
        lr=learning_rate,
        betas=(beta1, beta2),
        eps=epsilon,
        weight_decay=weight_decay,
    )
