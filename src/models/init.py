from __future__ import annotations

import torch.nn as nn


def init_linear(module: nn.Linear) -> None:
    nn.init.xavier_uniform_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def init_gru(module: nn.GRU) -> None:
    for name, param in module.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(param)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param)
        elif "bias" in name:
            nn.init.zeros_(param)


def init_transformer(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.Linear):
            init_linear(child)

