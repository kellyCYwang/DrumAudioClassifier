# Drum Audio Classifier

A deep learning project for automatic drum transcription. This system takes drum audio recordings and converts them into MIDI, MusicXML, and interactive drum sheet music visualizations.

**still underdeveloping. Not working properly.**

## Features

*   **Model Architecture**: Uses a **Conformer** (Convolutional Augmented Transformer) based architecture, combining a CNN with a Transformer-based encoder for capturing both local and global temporal dependencies.
*   **Input**: Raw audio waveforms (resampled to 16kHz).
*   **Output**:
    *   **MIDI**: Standard `.mid` files compatible with any DAW.
    *   **MusicXML**: Standard sheet music format.
    *   **HTML Viewer**: Interactive web-based drum sheet viewer using [OpenSheetMusicDisplay](https://github.com/opensheetmusicdisplay/opensheetmusicdisplay).
    *   **Text Script**: Human-readable timestamped hit list.
*   **Dataset**: Designed for the **E-GMD** (Expanded Groove MIDI Dataset).
*   **Augmentation**: Implements both waveform-domain (gain, noise) and spectrogram-domain (SpecAugment) augmentations for robust training.

## Installation

This project uses `uv` for fast dependency management.

1.  Clone the repository.
2.  Install `uv` (if not already installed):
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```
3.  Create a virtual environment and install dependencies:

    ```bash
    # Create a virtual environment
    uv venv

    # Activate the virtual environment
    source .venv/bin/activate

    # Install dependencies
    uv pip install -r requirements.txt
    ```

**Requirements include:**
*   `torch`, `torchaudio`
*   `pretty_midi` (for MIDI handling)
*   `music21` (for MusicXML generation)
*   `pandas`, `numpy`, `scipy`, `tqdm`, `tensorboard`

## Usage

### Inference (Transcription)

To transcribe an audio file:

```bash
python inference.py path/to/your/drum_audio.wav --output_dir output
```

**Outputs:**
The script will generate the following files in the `output` directory:
*   `filename.midi`: The transcribed MIDI file.
*   `filename.json`: Detailed hit predictions with timestamps and velocities.
*   `filename.txt`: A simple text script of the hits.
*   `filename.drum.musicxml`: A single-staff MusicXML file formatted for drum notation.
*   `filename.drum.html`: A standalone HTML file to view the drum sheet in your browser.

### Training

To train the model on the E-GMD dataset:

1.  Ensure your E-GMD dataset path is correctly set in `config.py` (or modify it to point to your data).
2.  Run the training script:

```bash
python train.py
```

**Training options:**
*   `--reload`: Resume training from the last checkpoint (`checkpoints/last.pt`).

**Configuration:**
Hyperparameters for model, data, and training are defined in `config.py`. You can adjust:
*   `ModelConfig`: Layers, heads, dimensions.
*   `TrainConfig`: Batch size, learning rate, epochs.
*   `AugmentConfig`: Augmentation probabilities and parameters to enrich the training dataset.

## Project Structure

*   `model.py`: Defines the `DrumConformer` architecture.
*   `train.py`: Main training loop with validation and TensorBoard logging.
*   `data.py`: `EGMDDataset` class for loading audio/MIDI pairs and preprocessing.
*   `features.py`: `LogMelExtractor` for computing Mel Spectrograms.
*   `inference.py`: Inference pipeline and visualization generation.
*   `config.py`: Configuration dataclasses.
*   `utils.py`: Utility functions for seeding, device selection, and MusicXML conversion helpers.
*   `metrics.py`: F1, Precision, and Recall calculation.


## Acknowledgements

*   **E-GMD Dataset**: [Magenta](https://magenta.tensorflow.org/datasets/e-gmd)
*   **OpenSheetMusicDisplay**: For the web-based sheet music rendering.
