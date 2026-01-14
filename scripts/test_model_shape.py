import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import torch
from model import DrumConformer

def main():
    B, n_mels, T, C = 4, 80, 500, 10
    x = torch.randn(B, n_mels, T)
    model = DrumConformer(num_classes=C, input_mels=n_mels)
    with torch.no_grad():
        y = model(x)
    print("input:", x.shape)
    print("output:", y.shape)
    assert y.shape == (B, T, C)
    print("OK: shape matches (B, T, C)")

if __name__ == "__main__":
    main()