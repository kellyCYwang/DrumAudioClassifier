import torch
import torch.nn as nn
import torchaudio
import math
from typing import Optional


class DrumConformer(nn.Module):
    def __init__(
        self,
        num_classes=9,
        input_mels=80,
        d_model=256,
        n_heads=4,
        num_layers=6,
        depthwise_conv_kernel_size=31,
        dropout=0.1,
    ):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, d_model, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )

        self.cnn_output_height = math.ceil(math.ceil(input_mels / 2) / 2)
        self.projection = nn.Linear(d_model * self.cnn_output_height, d_model)

        self.pe = PositionalEncoding(d_model, dropout)

        self.conformer = torchaudio.models.Conformer(
            input_dim=d_model,
            num_heads=n_heads,
            ffn_dim=d_model * 4,
            num_layers=num_layers,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            dropout=dropout,
        )

        self.output_layer = nn.Linear(d_model, num_classes)

    def forward(self, x, lengths: Optional[torch.Tensor] = None):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2)
        x = x.reshape(B, T, C * F)
        x = self.projection(x)
        # import pdb; pdb.set_trace()
        x = self.pe(x)
        if lengths is None:
            lengths = torch.tensor([x.size(1)] * B, device=x.device)
        x, _ = self.conformer(x, lengths)
        logits = self.output_layer(x)
        return logits


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:x.size(1), :].unsqueeze(0)
        return self.dropout(x)
