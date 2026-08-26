"""Shared multi-branch policy model for decentralized wildfire actors."""
from dataclasses import dataclass
from typing import Sequence

import torch
from benchmarl.models import Model, ModelConfig
from tensordict import TensorDictBase
from torch import nn


def _mlp(in_features, hidden_features, out_features=None):
    """Layer-normalized tanh MLP with an optional linear output."""
    layers = []
    previous = in_features
    for features in hidden_features:
        layers.extend((nn.Linear(previous, features), nn.LayerNorm(features),
                       nn.Tanh()))
        previous = features
    if out_features is not None:
        layers.append(nn.Linear(previous, out_features))
    return nn.Sequential(*layers)


class _ImageEncoder(nn.Module):
    """Encode any leading batch/agent dimensions of an HWC image tensor."""

    def __init__(self, height, width, channels, conv_channels, embedding_size):
        super().__init__()
        layers = []
        previous = channels
        for features in conv_channels:
            layers.extend((nn.Conv2d(previous, features, kernel_size=3,
                                     stride=2, padding=1), nn.ReLU()))
            previous = features
        self.cnn = nn.Sequential(*layers)
        with torch.no_grad():
            example = torch.zeros(1, channels, height, width)
            flattened = self.cnn(example).numel()
        self.projection = _mlp(flattened, (embedding_size,))
        self.embedding_size = embedding_size

    def forward(self, image):
        leading = image.shape[:-3]
        height, width, channels = image.shape[-3:]
        image = image.reshape(-1, height, width, channels)
        image = image.permute(0, 3, 1, 2).to(torch.float)
        encoded = self.projection(self.cnn(image).flatten(start_dim=1))
        return encoded.reshape(*leading, self.embedding_size)


class TerrainActor(Model):
    """Shared actor with independent fine, coarse, and vector encoders."""

    def __init__(self, **kwargs):
        conv_channels = tuple(kwargs.pop("conv_channels"))
        image_embedding = int(kwargs.pop("image_embedding"))
        vector_hidden = tuple(kwargs.pop("vector_hidden"))
        fusion_hidden = tuple(kwargs.pop("fusion_hidden"))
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
        if not self.input_has_agent_dim or self.centralised:
            raise ValueError("terrain actor requires decentralized agent inputs")
        if not self.share_params:
            raise ValueError("terrain actor requires shared policy parameters")

        prefix = (self.agent_group, "observation")
        self.fine_key = (*prefix, "fine")
        self.coarse_key = (*prefix, "coarse")
        self.vector_key = (*prefix, "vec")
        for key in (self.fine_key, self.coarse_key, self.vector_key):
            if key not in self.input_spec.keys(True, True):
                raise ValueError(f"actor input is missing {key}")

        fine_shape = self.input_spec[self.fine_key].shape[-3:]
        coarse_shape = self.input_spec[self.coarse_key].shape[-3:]
        vector_features = self.input_spec[self.vector_key].shape[-1]
        self.fine_encoder = _ImageEncoder(
            *fine_shape, conv_channels, image_embedding)
        self.coarse_encoder = _ImageEncoder(
            *coarse_shape, conv_channels, image_embedding)
        self.vector_encoder = _mlp(vector_features, vector_hidden)

        combined = 2 * image_embedding + vector_hidden[-1]
        output_features = self.output_leaf_spec.shape[-1]
        self.policy_head = _mlp(
            combined, fusion_hidden, out_features=output_features)
        # PPO is sensitive to the first policy step. A default Kaiming output
        # layer made one normalized-advantage minibatch jump to KL 0.118. The
        # usual small policy-head gain starts loc near zero and scale near its
        # mapping's neutral value while retaining nonzero gradients.
        nn.init.orthogonal_(self.policy_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.policy_head[-1].bias)
        self.to(self.device)

    def encode_vector(self, vector):
        """Expose the dedicated vector path for focused sensitivity tests."""
        return self.vector_encoder(vector.to(torch.float))

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        fine = self.fine_encoder(tensordict.get(self.fine_key))
        coarse = self.coarse_encoder(tensordict.get(self.coarse_key))
        vector = self.encode_vector(tensordict.get(self.vector_key))
        logits = self.policy_head(torch.cat((fine, coarse, vector), dim=-1))
        tensordict.set(self.out_key, logits)
        return tensordict


@dataclass
class TerrainActorConfig(ModelConfig):
    """Architecture settings for :class:`TerrainActor`."""

    conv_channels: Sequence[int] = (32, 64, 64)
    image_embedding: int = 128
    vector_hidden: Sequence[int] = (128, 128)
    fusion_hidden: Sequence[int] = (256, 256)

    @staticmethod
    def associated_class():
        return TerrainActor
