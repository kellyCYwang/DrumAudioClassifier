import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

import music21 as m21  
import copy  
  
def convert_midi_to_drum_xml(midi_path, output_xml_path):  
    # 1. Load the MIDI file  
    mf = m21.converter.parse(midi_path)  
      
    # 2. Define the Mapping  
    # Key = MIDI Note Number  
    # Value = (Visual Pitch on Staff, Notehead Type)  
    # Assumes a 5-line staff where 'F4' is bottom space, 'G5' is top space.  
    drum_mapping = {  
        35: ('F4', 'normal'), # Acoustic Bass Drum  
        36: ('F4', 'normal'), # Bass Drum 1 (Kick) -> Bottom Space  
        37: ('C5', 'x'),      # Side Stick  
        38: ('C5', 'normal'), # Acoustic Snare -> Middle Space  
        39: ('C5', 'normal'), # Hand Clap  
        40: ('C5', 'normal'), # Electric Snare  
        41: ('A4', 'normal'), # Low Floor Tom  
        42: ('G5', 'x'),      # Closed Hi Hat -> Top Space  
        43: ('A4', 'normal'), # High Floor Tom  
        44: ('E4', 'x'),      # Pedal Hi-Hat  
        45: ('F5', 'normal'), # Low Tom  
        46: ('G5', 'circle-x'),# Open Hi-Hat  
        47: ('F5', 'normal'), # Low-Mid Tom  
        48: ('F5', 'normal'), # Hi-Mid Tom  
        49: ('A5', 'x'),      # Crash Cymbal 1 -> Line above staff  
        50: ('G5', 'normal'), # High Tom  
        51: ('B5', 'x'),      # Ride Cymbal 1  
        57: ('A5', 'x'),      # Crash Cymbal 2  
        # Add more mappings as needed  
    }  
  
    # 3. Create a clean container for the new drum part  
    new_score = m21.stream.Score()  
    new_part = m21.stream.Part()  
      
    # Set the Clef to Percussion  
    new_part.append(m21.clef.PercussionClef())  
      
    # 4. Flatten the MIDI file to get all notes in chronological order  
    # (Handling tracks/channels can be complex, usually drums are Channel 10)  
    original_notes = mf.flat.notesAndRests  
  
    for el in original_notes:  
        new_el = None  
          
        # Handle Rests  
        if el.isRest:  
            new_el = m21.note.Rest()  
            new_el.duration = el.duration  
              
        # Handle Chords (Simultaneous drum hits)  
        elif el.isChord:  
            new_notes = []  
            for p in el.pitches:  
                if p.midi in drum_mapping:  
                    vis_pitch, head = drum_mapping[p.midi]  
                    n = m21.note.Note(vis_pitch)  
                    n.notehead = head  
                    # Optional: Stem direction logic (Kick down, Hands up)  
                    if p.midi in [35, 36]:   
                        n.stemDirection = 'down'  
                    else:  
                        n.stemDirection = 'up'  
                    new_notes.append(n)  
              
            if len(new_notes) > 0:  
                new_el = m21.chord.Chord(new_notes)  
                new_el.duration = el.duration  
  
        # Handle Single Notes  
        elif el.isNote:  
            if el.pitch.midi in drum_mapping:  
                vis_pitch, head = drum_mapping[el.pitch.midi]  
                new_el = m21.note.Note(vis_pitch)  
                new_el.notehead = head  
                new_el.duration = el.duration  
                if el.pitch.midi in [35, 36]:  
                    new_el.stemDirection = 'down'  
                else:  
                    new_el.stemDirection = 'up'  
  
        # Append to new part if we created a valid element  
        if new_el:  
            new_part.append(new_el)  
  
    new_score.insert(0, new_part)  
  
    # 5. Export to MusicXML  
    new_score.write('musicxml', fp=output_xml_path)  
    print(f"Successfully converted to {output_xml_path}")  
  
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
    #osmd-container {{ background: #222; padding: 12px; border-radius: 8px; }}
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
      pageBackgroundColor: "#222",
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


if __name__ == "__main__":
    # --- Usage ---  
    convert_midi_to_drum_xml("output/ophe_cut_one.midi", "output/ophe_cut_one_drum.xml")  
    write_osmd_html("output/ophe_cut_one_drum.xml", "output/ophe_cut_one_drum.html")