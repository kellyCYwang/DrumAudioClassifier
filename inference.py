from logging import raiseExceptions
import os
from typing import List, Dict

import torch
import torchaudio

from config import PipelineConfig
from features import LogMelExtractor, frames_to_seconds
from model import DrumConformer
try:
    import pretty_midi
except Exception:
    pretty_midi = None
try:
    from music21 import converter  # type: ignore
except Exception:
    converter = None
try:
    from music21 import stream, instrument, note, meter, tempo, clef  # type: ignore
except Exception:
    stream = None
    instrument = None
    note = None
    meter = None
    tempo = None
    clef = None


def predict_hits(audio_path: str, cfg: PipelineConfig, thresholds: Dict[int, float] | None = None) -> List[Dict]:
    wav, sr = torchaudio.load(audio_path)
    if sr != cfg.features.sample_rate:
        wav = torchaudio.functional.resample(wav, sr, cfg.features.sample_rate)
    wav = wav.mean(dim=0)

    extractor = LogMelExtractor(
        sample_rate=cfg.features.sample_rate,
        n_fft=cfg.features.n_fft,
        hop_length=cfg.features.hop_length,
        n_mels=cfg.features.n_mels,
        top_db=cfg.features.top_db,
        normalize=cfg.features.normalize,
    )
    mel = extractor(wav).unsqueeze(0)  # (1, n_mels, T)
    print(mel.shape)
    lengths = torch.tensor([mel.shape[-1]], dtype=torch.long)

    model = DrumConformer(
        num_classes=len(cfg.classes.classes),
        input_mels=cfg.features.n_mels,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        num_layers=cfg.model.num_layers,
        depthwise_conv_kernel_size=cfg.model.depthwise_conv_kernel_size,
        dropout=cfg.model.dropout,
    )

    ckpt_path = os.path.join(cfg.paths.checkpoints_dir, "best.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        logits = model(mel, lengths)
        probs = torch.sigmoid(logits)[0]  # (T, C)

    hits: List[Dict] = []
    C = probs.shape[-1]
    if thresholds is None:
        thresholds = {c: 0.5 for c in range(C)}
    for c in range(C):
        p = probs[:, c]
        thr = thresholds[c]
        above = (p >= thr).float()
        onset = (above[1:] - above[:-1]) > 0
        onset_idx = torch.where(onset)[0] + 1
        for f in onset_idx.tolist():
            time_sec = frames_to_seconds(f, cfg.features.hop_length, cfg.features.sample_rate)
            hits.append({"time": time_sec, "class": c, "velocity": float(p[f].item())})
    return hits


def write_midi(hits: List[Dict], cfg: PipelineConfig, output_path: str) -> None:
    if pretty_midi is None:
        raise RuntimeError("pretty_midi is not available; cannot write MIDI")
    note_default: Dict[int, int] = {}
    class_index = {c: i for i, c in enumerate(cfg.classes.classes)}
    for cname, notes in cfg.classes.midi_mapping.items():
        if cname in class_index and notes:
            note_default[class_index[cname]] = notes[0]
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, is_drum=True)
    for h in sorted(hits, key=lambda x: x["time"]):
        t = float(h["time"])
        c = int(h["class"])
        v = int(max(1, min(127, round(h["velocity"] * 127))))
        note = note_default.get(c, 38)
        start = t
        end = t + 0.05
        inst.notes.append(pretty_midi.Note(velocity=v, pitch=note, start=start, end=end))
    pm.instruments.append(inst)
    pm.write(output_path)


def hits_to_script(hits: List[Dict], cfg: PipelineConfig) -> str:
    class_names = cfg.classes.classes
    lines: List[str] = []
    for h in sorted(hits, key=lambda x: x["time"]):
        t = float(h["time"])  # seconds
        c = int(h["class"])   # class index
        v = float(h.get("velocity", 1.0))
        cname = class_names[c] if 0 <= c < len(class_names) else str(c)
        lines.append(f"{t:.3f}s\t{cname}\tvel={v:.3f}")
    return "\n".join(lines)


def midi_to_musicxml(midi_path: str, output_xml_path: str) -> str:
    if converter is None:
        raise RuntimeError("music21 is not available; cannot convert MIDI to MusicXML")
    score = converter.parse(midi_path)
    score.write("musicxml", fp=output_xml_path)
    return output_xml_path


def write_osmd_html(xml_path: str, output_html_path: str) -> None:
    with open(xml_path, "r", encoding="utf-8") as f:
        xml_content = f.read()
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Drum Transcription Viewer</title>
  <script src="https://unpkg.com/opensheetmusicdisplay@1.7.6/build/opensheetmusicdisplay.min.js"></script>
  <style>
    body {{ margin: 0; padding: 16px; font-family: system-ui, sans-serif; background: #111; color: #eee; }}
    #controls {{ margin-bottom: 12px; }}
    #osmd-container {{ background: #fff; padding: 12px; border-radius: 8px; }}
    button {{ padding: 6px 12px; margin-right: 8px; }}
  </style>
</head>
<body>
  <div id="controls">
    <button id="zoomOut">-</button>
    <button id="zoomIn">+</button>
    <span id="status"></span>
  </div>
  <div id="osmd-container"></div>
  <script>
    const xmlString = `{xml_content.replace("`", "\\`")}`;
    const container = document.getElementById("osmd-container");
    const status = document.getElementById("status");
    const osmd = new opensheetmusicdisplay.OpenSheetMusicDisplay(container, {{
      autoResize: true,
      drawTitle: true,
      drawPartNames: true,
      drawMeasureNumbers: true,
      pageBackgroundColor: "#ffffff",
      followCursor: false,
      backend: "svg"
    }});
    osmd.load(xmlString).then(() => {{
      osmd.render();
      status.textContent = "Rendered";
    }}).catch(err => {{
      console.error(err);
      status.textContent = "Failed to render: " + err;
    }});
    let zoom = 1.0;
    document.getElementById("zoomIn").onclick = () => {{ zoom = Math.min(2.0, zoom + 0.1); osmd.setZoom(zoom); osmd.render(); }};
    document.getElementById("zoomOut").onclick = () => {{ zoom = Math.max(0.5, zoom - 0.1); osmd.setZoom(zoom); osmd.render(); }};
  </script>
</body>
</html>
"""
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html)


def hits_to_musicxml_parts(hits: List[Dict], cfg: PipelineConfig, output_xml_path: str, bpm: int = 120) -> str:
    if stream is None or instrument is None or note is None or meter is None or tempo is None:
        raise RuntimeError("music21 is not available; cannot build MusicXML from hits")
    score = stream.Score()
    score.append(tempo.MetronomeMark(number=bpm))
    score.append(meter.TimeSignature('4/4'))
    groups = {
        "Hi-Hat": {"classes": {"hh_open", "hh_closed", "hh_pedal"}},
        "Snare": {"classes": {"snare"}},
        "Kick": {"classes": {"kick"}},
    }
    def to_ql(t: float) -> float:
        return t * bpm / 60.0
    for name, g in groups.items():
        part = stream.Part()
        part.id = name
        inst = instrument.Percussion()
        inst.partName = name
        part.insert(0, inst)
        for h in sorted(hits, key=lambda x: x["time"]):
            cidx = int(h["class"])
            cname = cfg.classes.classes[cidx] if 0 <= cidx < len(cfg.classes.classes) else ""
            if cname in g["classes"]:
                ql = to_ql(float(h["time"]))
                step = 0.25
                ql = round(ql / step) * step
                n = note.Unpitched()
                n.duration.quarterLength = 0.25
                n.volume.velocity = int(max(1, min(127, round(h.get("velocity", 1.0) * 127))))
                part.insert(ql, n)
        score.append(part)
    score.write("musicxml", fp=output_xml_path)
    return output_xml_path


def hits_to_musicxml_drum_staff(hits: List[Dict], cfg: PipelineConfig, output_xml_path: str, bpm: int = 120) -> str:
    if stream is None or instrument is None or note is None or meter is None or tempo is None:
        raise RuntimeError("music21 is not available; cannot build MusicXML from hits")
    score = stream.Score()
    part = stream.Part()
    part.append(tempo.MetronomeMark(number=bpm))
    part.append(meter.TimeSignature('4/4'))
    if clef is not None:
        part.append(clef.PercussionClef())
    part.insert(0, instrument.Percussion())
    def to_ql(t: float) -> float:
        return t * bpm / 60.0
    positions = {
        "hh_closed": ("G", 5, "x", "up"),
        "hh_open": ("G", 5, "circle-x", "up"),
        "hh_pedal": ("D", 4, "x", "down"),
        "ride": ("F", 5, "x", "up"),
        "crash": ("A", 5, "x", "up"),
        "snare": ("C", 5, "normal", "up"),
        "kick": ("F", 4, "normal", "down"),
        "high_tom": ("E", 5, "normal", "up"),
        "low_mid_tom": ("D", 5, "normal", "up"),
        "high_floor_tom": ("A", 4, "normal", "up"),
    }
    step = 0.25
    hits_sorted = sorted(hits, key=lambda x: x["time"])
    max_ql = 0.0
    items = []
    for h in hits_sorted:
        cname = cfg.classes.classes[int(h["class"])]
        if cname not in positions:
            continue
        ql = round(to_ql(float(h["time"])) / step) * step
        max_ql = max(max_ql, ql)
        items.append((ql, cname, float(h.get("velocity", 1.0))))
    measures = int(max_ql // 4) + 1
    for m in range(measures):
        meas = stream.Measure(number=m + 1)
        v_up = stream.Voice()
        v_down = stream.Voice()
        for ql, cname, vel in items:
            if int(ql // 4) != m:
                continue
            offset = ql - m * 4
            stepName, octave, head, stem = positions[cname]
            n = note.Unpitched()
            n.duration.quarterLength = step
            n.displayStep = stepName
            n.displayOctave = octave
            n.notehead = head
            n.stemDirection = stem
            n.volume.velocity = int(max(1, min(127, round(vel * 127))))
            if stem == "down":
                v_down.insert(offset, n)
            else:
                v_up.insert(offset, n)
        meas.insert(0, v_up)
        meas.insert(0, v_down)
        part.append(meas)
    score.append(part)
    score.write("musicxml", fp=output_xml_path)
    return output_xml_path


def midi_to_script(midi_path: str, cfg: PipelineConfig) -> str:
    if pretty_midi is None:
        raise RuntimeError("pretty_midi is not available; cannot read MIDI")
    pm = pretty_midi.PrettyMIDI(midi_path)
    class_index = {c: i for i, c in enumerate(cfg.classes.classes)}
    reverse_map: Dict[int, str] = {}
    for cname, notes in cfg.classes.midi_mapping.items():
        for n in notes:
            reverse_map[n] = cname
    events: List[Dict] = []
    for inst in pm.instruments:
        if not inst.is_drum:
            continue
        for note in inst.notes:
            cname = reverse_map.get(note.pitch, str(note.pitch))
            events.append({
                "time": float(note.start),
                "instrument": cname,
                "velocity": float(note.velocity) / 127.0,
            })
    events.sort(key=lambda x: x["time"])
    lines = [f"{e['time']:.3f}s\t{e['instrument']}\tvel={e['velocity']:.3f}" for e in events]
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=str)
    parser.add_argument("--output_dir", type=str, required=False, default='output')
    # parser.add_argument("--output_json", type=str, default=None)
    # parser.add_argument("--output_script", type=str, default=None, help="Save human-readable drum script from hits")
    # parser.add_argument("--script_from_midi", type=str, default=None, help="Generate script from an existing MIDI file")
    args = parser.parse_args()
    
    cfg = PipelineConfig()
    
    os.makedirs(args.output_dir, exist_ok=True)

    hits = predict_hits(args.audio, cfg)
    
    audio_name = os.path.splitext(os.path.basename(args.audio))[0]
    output_json = os.path.join(args.output_dir, audio_name + ".json")
    with open(output_json, "w") as f:
        json.dump(hits, f)

    output_midi = os.path.join(args.output_dir, audio_name + ".midi")
    write_midi(hits, cfg, output_midi)
    
    output_script = os.path.join(args.output_dir, audio_name + ".txt")
    text = hits_to_script(hits, cfg)
    with open(output_script, "w") as f:
        f.write(text)

    # Single percussion staff (all notes together in drum notation)
    drum_xml = os.path.join(args.output_dir, audio_name + ".drum.musicxml")
    drum_html = os.path.join(args.output_dir, audio_name + ".drum.html")
    if stream is not None:
        try:
            hits_to_musicxml_drum_staff(hits, cfg, drum_xml, bpm=120)
            write_osmd_html(drum_xml, drum_html)
            print(f"Wrote drum staff MusicXML to {drum_xml}")
            print(f"Wrote OSMD viewer to {drum_html}")
        except Exception as e:
            print(f"Failed to build drum staff MusicXML from hits: {e}")

    # base, _ = os.path.splitext(output_midi)
    # xml_path = base + ".musicxml"
    # html_path = base + ".html"
    # if converter is not None:
    #     try:
    #         midi_to_musicxml(output_midi, xml_path)
    #         write_osmd_html(xml_path, html_path)
    #         print(f"Wrote MusicXML to {xml_path}")
    #         print(f"Wrote OSMD viewer to {html_path}")
    #     except Exception as e:
    #         print(f"Failed to convert MIDI to MusicXML / render OSMD: {e}")
    # else:
    #     print("music21 not available; skipping MusicXML and OSMD viewer generation.")
