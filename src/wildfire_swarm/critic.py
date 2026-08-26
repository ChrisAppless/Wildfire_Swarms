"""Agent-conditioned centralized value model for wildfire MAPPO."""
from dataclasses import dataclass
from typing import Sequence

import torch
from tensordict import TensorDictBase
from torch import nn

from benchmarl.models import Model, ModelConfig

from .marl import GROUP


def _mlp(in_features, hidden_features, out_features=None):
    """Layer-normalized tanh MLP used by the critic's three branches."""
    layers = []
    previous = in_features
    for features in hidden_features:
        layers.extend((nn.Linear(previous, features), nn.LayerNorm(features),
                       nn.Tanh()))
        previous = features
    if out_features is not None:
        layers.append(nn.Linear(previous, out_features))
    return nn.Sequential(*layers)


class AgentConditionedCritic(Model):
    """Shared per-agent value head over global state and each local vector."""

    def __init__(self, **kwargs):
        local_features = kwargs.pop("local_features")
        conv_channels = tuple(kwargs.pop("conv_channels"))
        global_hidden = tuple(kwargs.pop("global_hidden"))
        local_hidden = tuple(kwargs.pop("local_hidden"))
        head_hidden = tuple(kwargs.pop("head_hidden"))
        super().__init__(
            input_spec=kwargs.pop("input_spec"),
            output_spec=kwargs.pop("output_spec"),
            agent_group=kwargs.pop("agent_group"),
            input_has_agent_dim=kwargs.pop("input_has_agent_dim"),
            n_agents=kwargs.pop("n_agents"),
            centralised=kwargs.pop("centralised"),
            share_params=kwargs.pop("share_params"),
            device=kwargs.pop("device"),
            action_spec=kwargs.pop("action_spec"),
            model_index=kwargs.pop("model_index"),
            is_critic=kwargs.pop("is_critic"),
        )
        if self.input_has_agent_dim or not self.centralised:
            raise ValueError("agent-conditioned critic requires global input")
        if self.share_params:
            raise ValueError(
                "BenchMARL share_param_critic must be false so MAPPO requests "
                "per-agent values; this model still shares all parameters")

        state_shape = self.input_spec["state"].shape
        if len(state_shape) != 3:
            raise ValueError(f"unexpected critic state shape: {state_shape}")
        self.in_keys.append((GROUP, "observation", "vec"))
        height, width, channels = state_shape

        conv = []
        previous = channels
        for features in conv_channels:
            conv.extend((nn.Conv2d(previous, features, kernel_size=3,
                                   stride=2, padding=1), nn.ReLU()))
            previous = features
        self.global_cnn = nn.Sequential(*conv)
        with torch.no_grad():
            example = torch.zeros(1, channels, height, width)
            cnn_features = self.global_cnn(example).numel()

        self.global_encoder = _mlp(cnn_features, global_hidden)
        self.global_embedding_features = global_hidden[-1]
        self.local_encoder = _mlp(local_features, local_hidden)
        combined = global_hidden[-1] + local_hidden[-1]
        self.value_head = _mlp(combined, head_hidden, out_features=1)
        self.to(self.device)

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        state = tensordict.get("state").to(torch.float)
        local = tensordict.get((GROUP, "observation", "vec")).to(torch.float)

        batch_shape = state.shape[:-3]
        height, width, channels = state.shape[-3:]
        state = state.reshape(-1, height, width, channels).permute(0, 3, 1, 2)
        global_features = self.global_cnn(state).flatten(start_dim=1)
        global_embedding = self.global_encoder(global_features).reshape(
            *batch_shape, self.global_embedding_features)
        local_embedding = self.local_encoder(local)
        expanded_global = global_embedding.unsqueeze(-2).expand(
            *global_embedding.shape[:-1], self.n_agents,
            global_embedding.shape[-1])
        value = self.value_head(torch.cat((expanded_global, local_embedding),
                                          dim=-1))
        tensordict.set(self.out_key, value)
        return tensordict


@dataclass
class AgentConditionedCriticConfig(ModelConfig):
    """Architecture settings for :class:`AgentConditionedCritic`."""

    local_features: int = 30
    conv_channels: Sequence[int] = (32, 64, 64, 64)
    global_hidden: Sequence[int] = (256,)
    local_hidden: Sequence[int] = (128, 128)
    head_hidden: Sequence[int] = (256, 128)

    @staticmethod
    def associated_class():
        return AgentConditionedCritic
