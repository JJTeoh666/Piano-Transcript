# V15 time–frequency piano recognizer

V15 uses four independent 2D residual CNNs to learn local patterns across time and logarithmic frequency. It has **13,957,238 parameters** and emits seven predictions on a 20 ms grid. The architecture identifier is `onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain` and its checkpoint format is **42**.

## From samples to notes

Both centered Hann STFTs process the same 16 kHz mono waveform, use constant padding and hop 320, and divide magnitude by half the FFT size. The 2,048- and 8,192-point transforms feed separate triangular filterbanks with the same 256 geometric centers from 27.5 to 8,000 Hz. Each triangle extends at least one FFT bin to either side, and its sampled weights sum to one. This keeps the bass filters populated at both resolutions. Apply `log1p(10 × filtered magnitude)` in float32 and stack the short and long results as channels.

| Per-task encoder | Output for four seconds, excluding batch |
|---|---|
| Shared short/long input | 2 channels × 256 bins × 201 frames |
| Residual stage 1 and frequency average pooling | 32 × 128 × 201 |
| Residual stage 2 and frequency average pooling | 48 × 64 × 201 |
| Residual stage 3 and frequency average pooling | 64 × 32 × 201 |
| Residual stage 4 and frequency average pooling | 96 × 16 × 201 |
| Flatten the ordered frequency bands and channels per frame | 201 × 1,536 |
| Linear projection, LayerNorm, GELU, dropout | 201 × 512 |

Each stage uses two bias-free 3×3 convolutions with stride one, padding one, eight-group normalization and dropout. GELU follows the first normalization and the residual addition. Width-changing shortcuts use a bias-free 1×1 convolution and GroupNorm. Average pooling halves only the frequency dimension. The local convolution-and-pooling receptive field covers 76 input frequency bins. GroupNorm and the subsequent bidirectional GRUs also use broader context.

Frame, pedal, offset and onset each have their own encoder, two-layer BiGRU (224 units per direction), LayerNorm and 288-channel temporal output CNN. The heads emit 88 values per frame for frame, velocity, onset and offset, plus three scalar pedal outputs. The offset correction uses live offset features and detached cross-task cues. Frame correction uses live raw-frame probabilities and detached onset, corrected-offset and pedal cues. Both correction outputs start at zero.

## Parameter budget

| Component | Parameters |
|---|---:|
| Four 2D residual CNNs | 1,037,440 |
| Four linear projections with LayerNorm | 3,151,872 |
| Four main BiGRUs and LayerNorms | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven acoustic heads | 102,595 |
| Offset and frame corrections | 519,088 |
| Three thresholds | 3 |
| **Total** | **13,957,238** |

With thresholds frozen, **13,957,235** parameters participate in optimization. This saves 16,802,688 parameters relative to v14.4. The four 2D encoders still retain spatial activations during training. Use the GPU preflight below to select a physical batch for the device.

## Training

Fresh automatic training creates v15. Defaults include `--freq-bins 256`, `--cnn2d-channels 32 48 64 96`, `--feature-width 512`, dropout 0.2 and three frozen 0.5 thresholds. Frequency bins must be divisible by 16, and each of the four channel counts by eight. Configuration and precision are saved with the checkpoint.

The 0.002 soft-orthogonality penalty applies once per optimizer update to the second 3×3 convolution in each first stage. Each default filter is a vector of 288 weights. Training uses 40 ms triangular event targets, sustain-extended notes, peak-protected random gain, AdamW with 0.001 decay on recognizer weights of rank two or higher, five warmup epochs and cosine decay from 0.0003 to 0.00001. Validation `note_f_avg` selects the primary checkpoint, and note F1 selects the separate best-note checkpoint.

`--amp auto` selects CUDA BF16 when supported, CUDA FP16 otherwise, and FP32 on CPU. The frontend, losses, metrics and orthogonality calculation use FP32. FP16 saves the gradient scaler for resume. Use `--amp none` for a full-precision comparison.

From the project root, run the short synthetic GPU preflight, then use the physical batch and accumulation pair that fit the target device. The preflight tests four- and eight-second windows independently.

```powershell
python -B -m diagnostics.v15_gpu_smoke --output diagnostics/v15-gpu-smoke.json
```

Local baseline, four seconds and 32 windows per recording:

```powershell
python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --output checkpoints/piano-v15.pt --epochs 100 --lr-horizon 100 --seconds 4 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --window-sampling uniform --seed 42 --amp auto --device cuda
python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume checkpoints/piano-v15.last.pt --output checkpoints/piano-v15.pt --seconds 4 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --epochs 50 --device cuda
```

For a separate eight-second experiment, use **16 windows per recording** to match the baseline's sampled audio duration per epoch. Repeat these window settings on resume and keep a separate output prefix.

```powershell
python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --output checkpoints/piano-v15-8s.pt --epochs 100 --lr-horizon 100 --seconds 8 --windows-per-file 16 --batch-size 16 --accumulation-steps 1 --window-sampling uniform --seed 42 --amp auto --device cuda
```

## Colab

Upload `piano-code-v15.tar` alongside `maestro-data.tar` in `My Drive/PianoTraining`. Select a GPU runtime. Mount Drive and extract the archives into a fresh project directory.

```python
from google.colab import drive
from pathlib import Path
import tarfile

drive.mount("/content/gdrive")
folder = Path("/content/gdrive/MyDrive/PianoTraining")
root = Path("/content/piano")
root.mkdir(exist_ok=True)
for archive_name in ("piano-code-v15.tar", "maestro-data.tar"):
    with tarfile.open(folder / archive_name) as archive:
        archive.extractall(root, filter="data")
```

In the next notebook cell:

```python
%cd /content/piano
!pip -q install -r requirements.txt
!python -B -m diagnostics.v15_gpu_smoke --output /content/v15-gpu-smoke.json
```

Start the baseline with one epoch on the 100-epoch schedule. Set `--batch-size` and `--accumulation-steps` to the measured pair for the clip length.

```python
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.pt --epochs 1 --lr-horizon 100 --seconds 4 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --window-sampling uniform --seed 42 --amp auto --workers 2 --device cuda
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.last.pt --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.pt --epochs 99 --seconds 4 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --workers 2 --device cuda
```

For the long-window run in Colab, use the same start and resume commands with `--seconds 8 --windows-per-file 16` and the `piano-v15-colab-8s` prefix on every checkpoint path.
