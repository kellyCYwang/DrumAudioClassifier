import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import pandas as pd

import torch
from torch.utils.data import Dataset
import torchaudio

try:
    import pretty_midi
except Exception:
    pretty_midi = None

from features import LogMelExtractor, seconds_to_frames
from config import PipelineConfig


@dataclass
class HitWindow:
    pre_ms: float = 20.0
    post_ms: float = 20.0


def default_class_index(classes: List[str]) -> Dict[str, int]:
    return {c: i for i, c in enumerate(classes)}


class EGMDDataset(Dataset):
    def __init__(
        self,
        root: str,
        meta: str,
        split: str,
        config: PipelineConfig,
        window_seconds: Optional[float] = None,
        hit_window: HitWindow = HitWindow(),
    ) -> None:
        super().__init__()
        self.root = root
        self.meta = meta
        self.split = split
        self.cfg = config
        self.window_seconds = window_seconds
        self.hit_window = hit_window

        self.sample_rate = self.cfg.features.sample_rate
        self.hop_length = self.cfg.features.hop_length
        self.n_mels = self.cfg.features.n_mels

        self.extractor = LogMelExtractor(
            sample_rate=self.sample_rate,
            n_fft=self.cfg.features.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            top_db=self.cfg.features.top_db,
            normalize=self.cfg.features.normalize,
        )

        self.class_index = default_class_index(self.cfg.classes.classes)
        self.note_to_class = self._build_note_to_class(self.cfg.classes.midi_mapping)
        print(f"note_to_class: {self.note_to_class}")

        self.items = self._scan_dataset()

    def _build_note_to_class(self, mapping: Dict[str, List[int]]) -> Dict[int, int]:
        note_to_class: Dict[int, int] = {}
        for cname, notes in mapping.items():
            if cname not in self.class_index:
                continue
            ci = self.class_index[cname]
            for n in notes:
                note_to_class[n] = ci
        return note_to_class

    def _scan_dataset(self) -> List[Tuple[str, str]]:
        
        df = pd.read_csv(self.meta)
        # drummer,session,id,style,bpm,beat_type,time_signature,duration,split,midi_filename,audio_filename,kit_name
        if self.split != "all":
            df = df[df["split"] == self.split]
        pairs = list(zip(df["audio_filename"], df["midi_filename"]))

        # for dirpath, _, filenames in os.walk(self.root):
        #     wavs = [f for f in filenames if f.lower().endswith(".wav")]
        #     for w in wavs:
        #         base = os.path.splitext(w)[0]
        #         mid_candidates = [
        #             f for f in filenames
        #             if f.lower().endswith(".mid") and os.path.splitext(f)[0] == base
        #         ]
        #         if mid_candidates:
        #             pairs.append((os.path.join(dirpath, w), os.path.join(dirpath, mid_candidates[0])))
        if not pairs:
            raise RuntimeError(f"No (wav, mid) pairs found under {self.root}")
        print(f"Split {self.split}: Found {len(pairs)} (wav, mid) pairs")
        return pairs

    def __len__(self) -> int:
        return len(self.items)

    def _parse_midi_hits(self, midi_path: str) -> List[Tuple[float, int]]:
        if pretty_midi is None:
            raise RuntimeError("pretty_midi is not available; please install pretty_midi for MIDI parsing")
        pm = pretty_midi.PrettyMIDI(midi_path)
        hits: List[Tuple[float, int]] = []
        for inst in pm.instruments:
            # E-GMD uses percussion channel; include all instruments to be safe
            for note in inst.notes:
                hits.append((float(note.start), int(note.pitch)))
        return hits

    def _hits_to_frame_targets(self, frames: int, hits: List[Tuple[float, int]]) -> torch.Tensor:
        C = len(self.class_index)
        y = torch.zeros(frames, C, dtype=torch.float32)
        pre = self.hit_window.pre_ms / 1000.0
        post = self.hit_window.post_ms / 1000.0
        for t_sec, note in hits:
            if note not in self.note_to_class:
                continue
            c = self.note_to_class[note]
            start_f = seconds_to_frames(max(0.0, t_sec - pre), self.hop_length, self.sample_rate)
            end_f = seconds_to_frames(t_sec + post, self.hop_length, self.sample_rate)
            start_f = max(0, min(frames - 1, start_f))
            end_f = max(0, min(frames - 1, end_f))
            y[start_f:end_f + 1, c] = 1.0
        return y

    def __getitem__(self, idx: int):
        wav_path, midi_path = self.items[idx]
        wav_path = os.path.join(self.root, wav_path)
        midi_path = os.path.join(self.root, midi_path)
        wav, sr = torchaudio.load(wav_path)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav.mean(dim=0)

        mel = self.extractor(wav)
        # Waveform-domain augmentations (gain, noise)
        if self.cfg.augment.enabled and (self.split == "train" or not self.cfg.augment.train_only):
            if torch.rand(()) < self.cfg.augment.wave_prob:
                gain_db = torch.empty(()).uniform_(self.cfg.augment.gain_db_min, self.cfg.augment.gain_db_max).item()
                mel = mel * (10 ** (gain_db / 20.0))
                snr = torch.empty(()).uniform_(self.cfg.augment.noise_snr_min, self.cfg.augment.noise_snr_max).item()
                power = mel.pow(2).mean().item()
                noise_power = power / (10 ** (snr / 10.0))
                noise = torch.randn_like(mel) * (noise_power ** 0.5)
                mel = mel + noise
        frames = mel.shape[1]
        hits = self._parse_midi_hits(midi_path)
        target = self._hits_to_frame_targets(frames, hits)

        if self.window_seconds is not None:
            win_frames = seconds_to_frames(self.window_seconds, self.hop_length, self.sample_rate)
            if frames > win_frames:
                start = torch.randint(0, frames - win_frames + 1, (1,)).item()
                mel = mel[:, start:start + win_frames]
                target = target[start:start + win_frames]

        # Spec-domain augmentations (frequency/time masking) after cropping
        if self.cfg.augment.enabled and (self.split == "train" or not self.cfg.augment.train_only):
            if torch.rand(()) < self.cfg.augment.spec_prob:
                for _ in range(self.cfg.augment.num_freq_masks):
                    f = torch.randint(0, self.cfg.augment.freq_mask_param + 1, (1,)).item()
                    f0 = torch.randint(0, max(1, self.n_mels - f), (1,)).item()
                    mel[f0:f0 + f, :] = 0.0
                for _ in range(self.cfg.augment.num_time_masks):
                    t = torch.randint(0, self.cfg.augment.time_mask_param + 1, (1,)).item()
                    t0 = torch.randint(0, max(1, mel.shape[1] - t), (1,)).item()
                    mel[:, t0:t0 + t] = 0.0

        return mel, target, mel.shape[1]