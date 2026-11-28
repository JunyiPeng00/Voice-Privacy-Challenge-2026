"""Speaker model of the timing attacker.

The input is the phone sequence of an utterance with the duration of every phone (from a forced alignment), as in
N. Tomashenko et al., "Analysis of speech temporal dynamics in the context of speaker verification and voice
anonymization", ICASSP 2025. Every phone is a one-hot vector scaled by its duration in frames; an ECAPA-TDNN over
the phone positions gives a 128-dimensional speaker embedding. A released model is a directory with
    model.safetensors   the weights
    model.json          phone inventory and provenance
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

FRAME_SECONDS = 0.01


class TDNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, dilation=dilation,
                              padding=(kernel - 1) * dilation // 2, bias=False)
        self.norm = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        return self.norm(F.relu(self.conv(x)))


class Res2NetBlock(nn.Module):
    def __init__(self, channels, scale, kernel, dilation):
        super().__init__()
        self.width = channels // scale
        self.blocks = nn.ModuleList([TDNNBlock(self.width, self.width, kernel, dilation) for _ in range(scale - 1)])

    def forward(self, x):
        pieces = torch.split(x, self.width, dim=1)
        outputs = [pieces[0]]
        for piece, block in zip(pieces[1:], self.blocks):
            outputs.append(block(piece + outputs[-1]))
        return torch.cat(outputs, dim=1)


class SEBlock(nn.Module):
    def __init__(self, channels, se_channels):
        super().__init__()
        self.fc1 = nn.Conv1d(channels, se_channels, 1)
        self.fc2 = nn.Conv1d(se_channels, channels, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean(dim=2, keepdim=True)))))


class SERes2NetBlock(nn.Module):
    def __init__(self, channels, kernel, dilation, scale=8, se_channels=128):
        super().__init__()
        self.tdnn1 = TDNNBlock(channels, channels, 1)
        self.res2net = Res2NetBlock(channels, scale, kernel, dilation)
        self.tdnn2 = TDNNBlock(channels, channels, 1)
        self.se = SEBlock(channels, se_channels)

    def forward(self, x):
        return self.se(self.tdnn2(self.res2net(self.tdnn1(x)))) + x


class AttentiveStatsPool(nn.Module):
    def __init__(self, channels, attention_channels=128):
        super().__init__()
        self.tdnn = nn.Conv1d(channels * 3, attention_channels, 1)
        self.proj = nn.Conv1d(attention_channels, channels, 1)

    def forward(self, x):
        mean = x.mean(dim=2, keepdim=True)
        std = torch.sqrt(((x - mean) ** 2).mean(dim=2, keepdim=True) + 1e-5)
        context = torch.cat((x, mean.expand_as(x), std.expand_as(x)), dim=1)
        attention = torch.softmax(self.proj(torch.tanh(self.tdnn(context))), dim=2)
        weighted_mean = (attention * x).sum(dim=2)
        weighted_std = torch.sqrt((attention * (x - weighted_mean.unsqueeze(2)) ** 2).sum(dim=2).clamp_min(1e-5))
        return torch.cat((weighted_mean, weighted_std), dim=1)


class DurationECAPA(nn.Module):
    """ECAPA-TDNN (the topology of the SpeechBrain VoxCeleb recipe) over phone positions."""

    def __init__(self, phones, embedding=128):
        super().__init__()
        self.projection = nn.Linear(phones, 128)
        self.block0 = TDNNBlock(128, 1024, 5, 1)
        self.blocks = nn.ModuleList([SERes2NetBlock(1024, 3, dilation) for dilation in (2, 3, 4)])
        self.mfa = TDNNBlock(3072, 3072, 1, 1)
        self.pool = AttentiveStatsPool(3072, 128)
        self.asp_bn = nn.BatchNorm1d(6144)
        self.fc = nn.Linear(6144, embedding)

    def forward(self, ids, durations):
        """
        Args:
            ids: phone ids [B, T]
            durations: phone durations in frames [B, T]

        Returns:
            speaker embeddings [B, embedding]

        The utterances of a batch have the same number of phones: the model was trained on chunks without padding.
        """
        # Linear(one_hot(phone) * duration) without building the one-hot tensor
        x = F.embedding(ids, self.projection.weight.t()) * durations.unsqueeze(-1) + self.projection.bias
        x = self.block0(x.transpose(1, 2))
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        x = self.mfa(torch.cat(features, dim=1))
        return self.fc(self.asp_bn(self.pool(x)))


def load_model(model_dir, device='cpu'):
    """Load a released model in evaluation mode.

    Returns:
        (DurationECAPA, content of model.json)
    """
    model_dir = Path(model_dir)
    with open(model_dir / 'model.json', encoding='utf-8') as f:
        meta = json.load(f)
    model = DurationECAPA(phones=len(meta['phones']))
    model.load_state_dict(load_file(str(model_dir / 'model.safetensors')))
    return model.to(device).eval(), meta
