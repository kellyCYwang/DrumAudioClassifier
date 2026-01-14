from typing import Tuple
import torch
import torchaudio


class LogMelExtractor(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        top_db: int = 80,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
            center=True,
        )
        self.ampl_to_db = torchaudio.transforms.AmplitudeToDB(top_db=top_db)
        self.normalize = normalize

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        mel = self.mel(wav)
        log_mel = self.ampl_to_db(mel)
        if self.normalize:
            mean = log_mel.mean(dim=(1, 2), keepdim=True)
            std = log_mel.std(dim=(1, 2), keepdim=True) + 1e-6
            log_mel = (log_mel - mean) / std
        return log_mel.squeeze(0)


def frames_to_seconds(frames: int, hop_length: int, sample_rate: int) -> float:
    return frames * hop_length / float(sample_rate)


def seconds_to_frames(seconds: float, hop_length: int, sample_rate: int) -> int:
    return int(round(seconds * sample_rate / float(hop_length)))