"""PyTorch framewise 88-note classifier."""

import math
import torch
import sys
from contextlib import nullcontext
from torch import nn
import torchaudio
from .learned_thresholds import (GlobalThresholds, PitchBalancedThresholds,
                                 PitchFourScoreThresholds, PitchFiveScoreThresholds,
                                 RegisterThresholds)
from .cqt import ConstantQ, HarmonicStack, HARMONICS, PIANO_BINS
from .timing import V128_HOP_LENGTH, validate_hop_length

SAMPLE_RATE = 16000
HOP_LENGTH = 320
LOW_NOTE = 21
HIGH_NOTE = 108
N_NOTES = HIGH_NOTE - LOW_NOTE + 1
V7_ARCHITECTURE = "onsets-multires-balanced"
FOURIER_ARCHITECTURE = "onsets-fourier-recurrent"
FOURIER_MODEL_VERSION = "8.1"
V9_ARCHITECTURE = "onsets-triple-residual-recurrent"
V9_MODEL_VERSION = "9"
V10_ARCHITECTURE = "onsets-cqt-harmonic-recurrent"
V10_MODEL_VERSION = "10"
V101_ARCHITECTURE = "onsets-stft-cqt-harmonic-recurrent"
V101_MODEL_VERSION = "10.1"
V11_ARCHITECTURE = "onsets-stft-fan-sustain-recurrent"
V11_MODEL_VERSION = "11"
V111_ARCHITECTURE = "onsets-dual-stft-sustain-recurrent"
V111_MODEL_VERSION = "11.1"
V12_ARCHITECTURE = "onsets-dual-stft-split-fan-sustain"
V12_MODEL_VERSION = "12"
V121_ARCHITECTURE = "onsets-dual-stft-parallel-fan-sustain"
V121_MODEL_VERSION = "12.1"
V122_ARCHITECTURE = "onsets-dual-stft-separate-fan-sustain"
V122_MODEL_VERSION = "12.2"
V123_ARCHITECTURE = "onsets-dual-stft-separate-fan-sustain-large"
V123_MODEL_VERSION = "12.3"
V124_ARCHITECTURE = "onsets-dual-stft-pregru-residual-fan-sustain"
V124_MODEL_VERSION = "12.4"
V125_ARCHITECTURE = "onsets-dual-stft-linear-pregru-residual-fan-sustain"
V125_MODEL_VERSION = "12.5"
V126_ARCHITECTURE = "onsets-dual-stft-linear-heads-fan-sustain"
V126_MODEL_VERSION = "12.6"
V127_ARCHITECTURE = "onsets-dual-stft-linear-heads-sustain"
V127_MODEL_VERSION = "12.7"
V128_ARCHITECTURE = "onsets-dual-stft-linear-heads-sustain-10ms"
V128_MODEL_VERSION = "12.8"
V129_ARCHITECTURE = "onsets-long-stft-linear-heads-sustain"
V129_MODEL_VERSION = "12.9"
V1210_ARCHITECTURE = "onsets-dual-stft-separate-cnn-sustain"
V1210_MODEL_VERSION = "12.10"
V13_ARCHITECTURE = "onsets-dual-stft-dual-gru-sustain"
V13_MODEL_VERSION = "13"
V131_ARCHITECTURE = "onsets-dual-stft-triple-gru-sustain"
V131_MODEL_VERSION = "13.1"
V132_ARCHITECTURE = "onsets-single-stft-triple-gru-sustain"
V132_MODEL_VERSION = "13.2"
V133_ARCHITECTURE = "onsets-dual-stft-triple-gru-no-bypass-sustain"
V133_MODEL_VERSION = "13.3"
V134_ARCHITECTURE = "onsets-dual-stft-four-gru-no-bypass-sustain"
V134_MODEL_VERSION = "13.4"
V135_ARCHITECTURE = "onsets-single-stft-four-gru-no-bypass-sustain"
V135_MODEL_VERSION = "13.5"
V136_ARCHITECTURE = "onsets-single-stft-four-gru-plain-cnn-sustain"
V136_MODEL_VERSION = "13.6"
V137_ARCHITECTURE = "onsets-single-stft-four-residual-four-gru-sustain"
V137_MODEL_VERSION = "13.7"
V138_ARCHITECTURE = "onsets-single-logmel-four-residual-four-gru-sustain"
V138_MODEL_VERSION = "13.8"
V14_ARCHITECTURE = "onsets-dual-logmel-four-residual-four-gru-sustain"
V14_MODEL_VERSION = "14"
V141_ARCHITECTURE = "onsets-single-logmel-projected-four-residual-four-gru-sustain"
V141_MODEL_VERSION = "14.1"
V142_ARCHITECTURE = "onsets-dual-logmel-coordinated-four-gru-sustain"
V142_MODEL_VERSION = "14.2"
V143_ARCHITECTURE = "onsets-dual-logmel-narrow-orthogonal-coordinated-four-gru-sustain"
V143_MODEL_VERSION = "14.3"
V144_ARCHITECTURE = "onsets-dual-logmel-orthogonal-coordinated-four-gru-sustain"
V144_MODEL_VERSION = "14.4"
V145_ARCHITECTURE = "onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain"
V145_MODEL_VERSION = "14.5"
V146_ARCHITECTURE = "onsets-dual-logmel-normalized-skip-orthogonal-coordinated-four-gru-sustain"
V146_MODEL_VERSION = "14.6"
V15_ARCHITECTURE = "onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain"
V15_MODEL_VERSION = "15"
V152_ARCHITECTURE = "onsets-dual-logfreq-2d-cnn-coordinated-four-gru-linear-sustain"
V152_MODEL_VERSION = "15.2"
V153_ARCHITECTURE = "onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain"
V153_MODEL_VERSION = "15.3"
V153_WINDOW_SECONDS = 6.0
V16_ARCHITECTURE = "onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain"
V16_MODEL_VERSION = "16"
V16_WINDOW_SECONDS = 6.0
V161_ARCHITECTURE = "onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain"
V161_MODEL_VERSION = "16.1"
V161_WINDOW_SECONDS = 6.0
V161_LONG_FFT = 8192
V161_RELEASE_FRAMES = 6
V161_PEDAL_DROPOUT = 0.35
# V16 family: shared frequency-attention encoder with 88 key queries.
KEY_QUERY_ARCHITECTURES = (V16_ARCHITECTURE, V161_ARCHITECTURE)
# Six-second, onset-velocity-coordinated family that shares V15.3 training defaults.
REFINED_ARCHITECTURES = (V153_ARCHITECTURE, V16_ARCHITECTURE, V161_ARCHITECTURE)
V15_ARCHITECTURES = (V15_ARCHITECTURE, V152_ARCHITECTURE, V153_ARCHITECTURE, V16_ARCHITECTURE, V161_ARCHITECTURE)
V15_CNN_CHANNELS = {
    V15_ARCHITECTURE: (32, 48, 64, 96),
    V152_ARCHITECTURE: (32, 64, 96, 128),
    V153_ARCHITECTURE: (32, 48, 64, 96),
    # V16: (stem 1, stem 2, attention width, per-key readout width)
    V16_ARCHITECTURE: (32, 64, 96, 16),
    V161_ARCHITECTURE: (32, 64, 96, 16),
}
DEFAULT_ARCHITECTURE = V15_ARCHITECTURE
FOUR_SCORE_ARCHITECTURES = (FOURIER_ARCHITECTURE, V9_ARCHITECTURE, V10_ARCHITECTURE, V101_ARCHITECTURE)
FIVE_SCORE_ARCHITECTURES = (V11_ARCHITECTURE, V111_ARCHITECTURE, V12_ARCHITECTURE,
                            V121_ARCHITECTURE, V122_ARCHITECTURE, V123_ARCHITECTURE,
                            V124_ARCHITECTURE, V125_ARCHITECTURE, V126_ARCHITECTURE,
                            V127_ARCHITECTURE, V128_ARCHITECTURE, V129_ARCHITECTURE, V1210_ARCHITECTURE, V13_ARCHITECTURE,
                            V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES)
AVGF_ARCHITECTURES = (*FOUR_SCORE_ARCHITECTURES, *FIVE_SCORE_ARCHITECTURES)
BALANCED_ARCHITECTURES = (V7_ARCHITECTURE, *AVGF_ARCHITECTURES)
RECURRENT_CONV_ARCHITECTURES = ("onsets-recurrent", "onsets-recurrent-global",
                               "onsets-multires-global", V7_ARCHITECTURE)
MULTIRES_ARCHITECTURES = ("onsets-multires-global", *BALANCED_ARCHITECTURES)


def default_selection_metric(architecture, model_version=None):
    if architecture in (V146_ARCHITECTURE, *V15_ARCHITECTURES):
        return "note_f_avg"
    if architecture in (V9_ARCHITECTURE, V10_ARCHITECTURE, V101_ARCHITECTURE, *FIVE_SCORE_ARCHITECTURES):
        return "avgf_loss"
    if architecture == FOURIER_ARCHITECTURE:
        return "note_macro_f0123" if model_version == "8" else "avgf_loss"
    if architecture == V7_ARCHITECTURE:
        return "note_macro_f03"
    return "f1" if architecture == "frame" else "note_f_avg"


def checkpoint_format_version(architecture):
    return {"frame": 4, "onsets": 4, "onsets-calibrated": 5, "onsets-recurrent": 5,
            "onsets-recurrent-global": 6, "onsets-multires-global": 7,
            V7_ARCHITECTURE: 8, FOURIER_ARCHITECTURE: 9, V9_ARCHITECTURE: 10,
            V10_ARCHITECTURE: 11, V101_ARCHITECTURE: 12, V11_ARCHITECTURE: 13,
            V111_ARCHITECTURE: 14, V12_ARCHITECTURE: 15,
            V121_ARCHITECTURE: 16, V122_ARCHITECTURE: 17, V123_ARCHITECTURE: 18,
            V124_ARCHITECTURE: 19, V125_ARCHITECTURE: 20,
            V126_ARCHITECTURE: 21, V127_ARCHITECTURE: 22,
            V128_ARCHITECTURE: 23, V129_ARCHITECTURE: 24, V13_ARCHITECTURE: 25,
            V131_ARCHITECTURE: 26, V132_ARCHITECTURE: 27, V133_ARCHITECTURE: 28, V134_ARCHITECTURE: 29, V135_ARCHITECTURE: 30, V136_ARCHITECTURE: 31, V137_ARCHITECTURE: 32, V138_ARCHITECTURE: 34, V1210_ARCHITECTURE: 33, V14_ARCHITECTURE: 35, V141_ARCHITECTURE: 36, V142_ARCHITECTURE: 37, V143_ARCHITECTURE: 38, V144_ARCHITECTURE: 39, V145_ARCHITECTURE: 40, V146_ARCHITECTURE: 41, V15_ARCHITECTURE: 42, V152_ARCHITECTURE: 43, V153_ARCHITECTURE: 44, V16_ARCHITECTURE: 45, V161_ARCHITECTURE: 46}[architecture]


class PianoNet(nn.Module):
    architecture = "frame"

    def __init__(self) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=2048, win_length=2048,
            hop_length=HOP_LENGTH, n_mels=128, f_min=27.5, f_max=8000.0,
            power=2.0, center=True,
        )
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        )
        # Preserve absolute frequency position: averaging it away makes pitch
        # classification nearly impossible for a convolutional model.
        self.head = nn.Conv1d(64 * 16, N_NOTES, 1)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        # Input [batch, samples]; output [batch, frames, 88] logits.
        mel = torch.log1p(self.mel(wave).clamp_min(0))
        x = self.features(mel.unsqueeze(1)).flatten(1, 2)
        return self.head(x).transpose(1, 2)


class PortableGRU(nn.GRU):
    """Allow native CUDA recurrence without loading cuDNN RNN descriptors."""

    def __init__(self, *args, use_cudnn: bool = True, **kwargs):
        self.use_cudnn = use_cudnn
        super().__init__(*args, **kwargs)

    def flatten_parameters(self):
        if self.use_cudnn:
            super().flatten_parameters()

    def forward(self, sequence, hx=None):
        context = torch.backends.cudnn.flags(enabled=False) if sequence.is_cuda and not self.use_cudnn else nullcontext()
        with context:
            return super().forward(sequence, hx)


class OnsetsPianoNet(PianoNet):
    """Offline CNN + bidirectional GRU with onset-conditioned note frames."""

    architecture = "onsets"

    def __init__(self, hidden_size: int = 128, gru_layers: int = 2,
                 dropout: float = 0.2, rnn_backend: str = "auto") -> None:
        if hidden_size < 1 or gru_layers < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("GRU size/layer count must be positive and backend auto, native or cudnn.")
        super().__init__()
        del self.head
        self.config = {"architecture": self.architecture, "hidden_size": hidden_size,
                       "gru_layers": gru_layers, "dropout": dropout, "rnn_backend": rnn_backend}
        self.projection = nn.Sequential(nn.Linear(64 * 16, 256), nn.LayerNorm(256),
                                        nn.ReLU(), nn.Dropout(dropout))
        # The installed Windows nightly completes cuDNN GRU computation but
        # exits abnormally on shutdown. Native recurrence passes that check.
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(256, hidden_size, num_layers=gru_layers, use_cudnn=use_cudnn,
                               batch_first=True, bidirectional=True,
                               dropout=dropout if gru_layers > 1 else 0)
        width = hidden_size * 2
        self.onset_head = nn.Linear(width, N_NOTES)
        self.frame_head = nn.Linear(width + N_NOTES, N_NOTES)
        self.offset_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        self.pedal_head = nn.Linear(width, 1)

    def forward(self, wave: torch.Tensor) -> dict[str, torch.Tensor]:
        sequence, _ = self.temporal(self.acoustic_features(wave))
        return self.predict_heads(sequence)

    def acoustic_features(self, wave):
        mel = torch.log1p(self.mel(wave).clamp_min(0))
        features = self.extract_features(mel.unsqueeze(1)).flatten(1, 2).transpose(1, 2)
        return self.projection(features)

    def predict_heads(self, sequence):
        onset = self.onset_head(sequence)
        frame = self.frame_head(torch.cat((sequence, onset.sigmoid()), dim=-1))
        return {"frame": frame, "onset": onset, "offset": self.offset_head(sequence),
                "velocity": self.velocity_head(sequence), "pedal": self.pedal_head(sequence)}

    def extract_features(self, mel):
        return self.features(mel)


def model_config(model: nn.Module) -> dict:
    return getattr(model, "config", {"architecture": "frame"})


class CalibratedPianoNet(OnsetsPianoNet):
    """Onset model expanded with learned frame/onset/offset register decisions."""

    architecture = "onsets-calibrated"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.threshold_module = RegisterThresholds()

    def learned_thresholds(self):
        return self.threshold_module.export()


class RecurrentConvBlock(nn.Module):
    """Refine a frequency/time feature map with shared convolutional feedback."""

    def __init__(self, channels: int, steps: int = 3):
        super().__init__()
        if steps < 2:
            raise ValueError("Recurrent convolution requires at least two refinement steps.")
        self.steps = steps
        self.drive = nn.Conv2d(channels, channels, 3, padding=1)
        self.feedback = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(8, channels)
        # An old checkpoint initially produces the same predictions. The scale
        # learns first; feedback weights receive gradients once it moves from zero.
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, features):
        drive = self.drive(features)
        hidden = torch.zeros_like(features)
        for _ in range(self.steps):
            hidden = torch.relu(self.norm(drive + self.feedback(hidden)))
        return features + self.scale.tanh() * hidden


class RecurrentPianoNet(CalibratedPianoNet):
    """Recurrent convolution at two CNN stages, followed by the sequence GRU."""

    architecture = "onsets-recurrent"

    def __init__(self, conv_steps: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.config["conv_steps"] = conv_steps
        self.recurrent_blocks = nn.ModuleDict({
            "stage2": RecurrentConvBlock(32, conv_steps),
            "stage4": RecurrentConvBlock(64, conv_steps),
        })

    def extract_features(self, mel):
        for index, layer in enumerate(self.features):
            mel = layer(mel)
            if index == 7:  # Second pool: [batch, 32 channels, 32 frequencies, time].
                mel = self.recurrent_blocks["stage2"](mel)
            elif index == 14:  # Final CNN activation: [batch, 64, 16, time].
                mel = self.recurrent_blocks["stage4"](mel)
        return mel


class GlobalRecurrentPianoNet(RecurrentPianoNet):
    """Version 5: recurrent CNN + GRU with three global learned thresholds."""

    architecture = "onsets-recurrent-global"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.threshold_module = GlobalThresholds()
        # Fresh training activates both recurrence branches immediately.
        for block in self.recurrent_blocks.values():
            nn.init.uniform_(block.scale, -0.05, 0.05)


class MultiResolutionPianoNet(GlobalRecurrentPianoNet):
    """Version 6: preserve strike timing and add detailed low-frequency features."""

    architecture = "onsets-multires-global"

    def __init__(self, long_fft=8192, release_frames=3, **kwargs):
        if long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long FFT must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        super().__init__(**kwargs)
        self.config.update(long_fft=long_fft, release_frames=release_frames)
        self.long_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=long_fft, win_length=long_fft,
            hop_length=HOP_LENGTH, n_mels=256, f_min=20.0, f_max=2000.0,
            power=2.0, center=True, pad_mode="constant")
        self.long_features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2, 1)))
        self.long_projection = nn.Sequential(nn.Linear(32 * 32, 256), nn.LayerNorm(256),
                                             nn.ReLU(), nn.Dropout(self.config["dropout"]))
        self.long_scale = nn.Parameter(torch.empty(()).uniform_(0.01, 0.05))
        # Releases can depend on note activity, strikes and pedal state.
        width = self.config["hidden_size"] * 2
        self.offset_refinement = nn.Sequential(nn.Linear(width + 2 * N_NOTES + 1, 128),
                                               nn.ReLU(), nn.Linear(128, N_NOTES))
        # A v5 transfer initially retains its exact recognizer predictions.
        nn.init.zeros_(self.offset_refinement[-1].weight)
        nn.init.zeros_(self.offset_refinement[-1].bias)

    def acoustic_features(self, wave):
        short = super().acoustic_features(wave)
        mel = torch.log1p(self.long_mel(wave).clamp_min(0))
        long = self.long_features(mel.unsqueeze(1)).flatten(1, 2).transpose(1, 2)
        return short + self.long_scale.tanh() * self.long_projection(long)

    def predict_heads(self, sequence):
        output = super().predict_heads(sequence)
        context = torch.cat((sequence, output["frame"].sigmoid(), output["onset"].sigmoid(),
                             output["pedal"].sigmoid()), dim=-1)
        output["offset"] = output["offset"] + self.offset_refinement(context)
        return output


class BalancedPianoNet(MultiResolutionPianoNet):
    """Version 7: multi-resolution recognizer with pitch-balanced gradient cutoffs."""

    architecture = V7_ARCHITECTURE

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.threshold_module = PitchBalancedThresholds()


class FourierMixing(nn.Module):
    """Learn channel mixing in temporal Fourier space, with a real DC matrix."""

    def __init__(self, width, modes=9, padding=8):
        super().__init__()
        if width < 1 or modes < 1 or padding < 0:
            raise ValueError("Fourier width/modes must be positive and padding nonnegative.")
        self.modes, self.padding = modes, padding
        self.dc_weight = nn.Parameter(torch.randn(width, width) / width ** 0.5)
        # Store real/imaginary parts as real parameters for portable AdamW state.
        # DC has no imaginary component, so every default parameter is usable.
        self.band_weight = nn.Parameter(torch.randn(modes - 1, width, width, 2)
                                        / (2 * width) ** 0.5)

    def forward(self, sequence):
        length = sequence.shape[1]
        if length < 1:
            raise ValueError("Fourier mixing needs at least one time frame.")
        original_dtype = sequence.dtype
        # FFT supports arbitrary clip lengths in float32 on CUDA.
        if sequence.dtype in (torch.float16, torch.bfloat16):
            sequence = sequence.float()
        if self.padding:
            sequence = nn.functional.pad(sequence.transpose(1, 2),
                                         (self.padding, self.padding)).transpose(1, 2)
        spectrum = torch.fft.rfft(sequence, dim=1, norm="ortho")
        modes = min(self.modes, spectrum.shape[1])
        mixed = torch.zeros_like(spectrum)
        mixed[:, 0] = (spectrum[:, 0].real @ self.dc_weight.to(sequence.dtype)).to(spectrum.dtype)
        if modes > 1:
            weights = torch.view_as_complex(self.band_weight[:modes - 1].to(sequence.dtype).contiguous())
            mixed[:, 1:modes] = torch.einsum("bmi,mio->bmo", spectrum[:, 1:modes], weights)
        result = torch.fft.irfft(mixed, n=sequence.shape[1], dim=1, norm="ortho")
        return result[:, self.padding:self.padding + length].to(original_dtype)


class FourierAnalysisLayer(nn.Module):
    """FAN projection: concatenate learned cosine, sine and aperiodic features."""

    def __init__(self, input_width, output_width):
        super().__init__()
        if input_width < 1 or output_width < 4:
            raise ValueError("FAN input width must be positive and output width at least four.")
        periodic = output_width // 4
        self.periodic = nn.Linear(input_width, periodic, bias=False)
        self.aperiodic = nn.Linear(input_width, output_width - 2 * periodic)

    def forward(self, features):
        phase = self.periodic(features)
        return torch.cat((phase.cos(), phase.sin(),
                          nn.functional.gelu(self.aperiodic(features))), dim=-1)


class FourierTemporalBlock(nn.Module):
    """Combine global Fourier mixing, local time convolution and residual FAN."""

    def __init__(self, width, modes=9, dropout=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.spectral = FourierMixing(width, modes)
        self.local = nn.Conv1d(width, width, 3, padding=1)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(FourierAnalysisLayer(width, width), nn.Dropout(dropout),
                                 nn.Linear(width, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence):
        normalized = self.norm(sequence)
        local = self.local(normalized.transpose(1, 2)).transpose(1, 2)
        sequence = sequence + self.dropout(nn.functional.gelu(self.spectral(normalized) + local))
        return sequence + self.dropout(self.mlp(self.mlp_norm(sequence)))


class FourierSpectralEncoder(nn.Module):
    """Keep absolute frequency positions while pooling only the frequency axis."""

    def __init__(self, bands, width, dropout=0.2):
        super().__init__()
        layers = []
        previous = 1
        for stage, channels in enumerate((16, 32, 64, 128)):
            layers.extend((nn.Conv2d(previous, channels, 3, padding=1),
                           nn.GroupNorm(8, channels), nn.GELU()))
            if stage < 3 or bands == 256:
                layers.append(nn.MaxPool2d((2, 1)))
            previous = channels
        self.convolution = nn.Sequential(*layers)
        self.projection = nn.Sequential(nn.Linear(128 * 16, width), nn.LayerNorm(width),
                                        nn.GELU(), nn.Dropout(dropout))

    def forward(self, mel):
        features = self.convolution(mel.unsqueeze(1)).flatten(1, 2).transpose(1, 2)
        return self.projection(features)


class FourierRecurrentPianoNet(nn.Module):
    """V8/V8.1: dual FFT/CNN encoders, Fourier Analysis Network layers and BiGRU."""

    architecture = FOURIER_ARCHITECTURE
    model_version = FOURIER_MODEL_VERSION

    def __init__(self, feature_width=384, fourier_modes=9, fourier_layers=2,
                 hidden_size=192, gru_layers=2, dropout=0.2, rnn_backend="auto",
                 long_fft=8192, release_frames=3):
        super().__init__()
        sizes = (feature_width, fourier_modes, fourier_layers, hidden_size, gru_layers)
        if any(not isinstance(value, int) or value < 1 for value in sizes):
            raise ValueError("Fourier/GRU dimensions and layer counts must be positive integers.")
        if feature_width < 4:
            raise ValueError("FAN feature width must be at least four.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long FFT must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           fourier_modes=fourier_modes, fourier_layers=fourier_layers,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, long_fft=long_fft, release_frames=release_frames)
        self.short_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=2048, win_length=2048, hop_length=HOP_LENGTH,
            n_mels=128, f_min=20.0, f_max=8000.0, center=True, pad_mode="constant")
        self.long_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            n_mels=256, f_min=20.0, f_max=8000.0, center=True, pad_mode="constant")
        self.short_encoder = FourierSpectralEncoder(128, feature_width, dropout)
        self.long_encoder = FourierSpectralEncoder(256, feature_width, dropout)
        self.fusion = nn.Sequential(FourierAnalysisLayer(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.Dropout(dropout))
        self.fourier = nn.Sequential(*[FourierTemporalBlock(feature_width, fourier_modes, dropout)
                                      for _ in range(fourier_layers)])
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                                   batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                                   dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self.onset_head = nn.Linear(width, N_NOTES)
        self.frame_head = nn.Linear(width + N_NOTES, N_NOTES)
        self.offset_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        self.pedal_head = nn.Linear(width, 1)
        self.offset_refinement = nn.Sequential(nn.Linear(width + 2 * N_NOTES + 1, hidden_size),
                                               nn.GELU(), nn.Linear(hidden_size, N_NOTES))
        self.threshold_module = PitchFourScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(self.short_mel(wave).clamp_min(0)))
        long = self.long_encoder(torch.log1p(self.long_mel(wave).clamp_min(0)))
        features = self.fourier(self.fusion(torch.cat((short, long), dim=-1)))
        sequence, _ = self.temporal(features)
        sequence = self.sequence_norm(sequence)
        onset = self.onset_head(sequence)
        frame = self.frame_head(torch.cat((sequence, onset.sigmoid()), dim=-1))
        pedal = self.pedal_head(sequence)
        context = torch.cat((sequence, frame.sigmoid(), onset.sigmoid(), pedal.sigmoid()), dim=-1)
        offset = self.offset_head(sequence) + self.offset_refinement(context)
        return {"frame": frame, "onset": onset, "offset": offset,
                "velocity": self.velocity_head(sequence), "pedal": pedal}

    def learned_thresholds(self):
        return self.threshold_module.export()


class RawFANEncoder(nn.Module):
    """Centered raw Hann windows, learned FAN features and local temporal CNN."""

    def __init__(self, width, dropout=0.2, window_size=2048):
        super().__init__()
        self.window_size = window_size
        self.register_buffer("window", torch.hann_window(self.window_size))
        self.fan = FourierAnalysisLayer(self.window_size, width)
        self.norm = nn.LayerNorm(width)
        self.convolution = nn.Sequential(nn.Conv1d(width, width, 3, padding=1),
                                         nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(dropout))

    def raw_frames(self, wave):
        # Centers are 0, 320, ...; constant padding matches both centered STFTs.
        padded = nn.functional.pad(wave, (self.window_size // 2, self.window_size // 2))
        return padded.unfold(-1, self.window_size, HOP_LENGTH) * self.window

    def forward(self, wave):
        features = self.norm(self.fan(self.raw_frames(wave)))
        return self.convolution(features.transpose(1, 2)).transpose(1, 2)


class ResidualTemporalCNN(nn.Module):
    """Two temporal convolutions with a direct, unscaled residual connection."""

    def __init__(self, width, dropout=0.2):
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv1d(width, 2 * width, 3, padding=1), nn.GroupNorm(8, 2 * width),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(2 * width, width, 3, padding=1), nn.GroupNorm(8, width), nn.Dropout(dropout))

    def forward(self, sequence):
        residual = self.convolution(sequence.transpose(1, 2)).transpose(1, 2)
        return nn.functional.gelu(sequence + residual)


class InputProjectedResidualTemporalCNN(nn.Module):
    """Reduce concatenated inputs inside a CNN, with a learned residual skip."""

    def __init__(self, input_width, width, dropout=0.2, hidden_width=None):
        super().__init__()
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8
               for value in (input_width, width)):
            raise ValueError("CNN widths must be integers at least 16 and divisible by eight.")
        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be inside [0,1).")
        hidden_width = 2 * width if hidden_width is None else hidden_width
        if isinstance(hidden_width, bool) or not isinstance(hidden_width, int) or hidden_width < 16 or hidden_width % 8:
            raise ValueError("CNN hidden width must be an integer at least 16 and divisible by eight.")
        self.convolution = nn.Sequential(
            nn.Conv1d(input_width, hidden_width, 3, padding=1), nn.GroupNorm(8, hidden_width),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_width, width, 3, padding=1), nn.GroupNorm(8, width), nn.Dropout(dropout))
        self.skip = nn.Conv1d(input_width, width, 1, bias=True)

    def forward(self, sequence):
        channels_first = sequence.transpose(1, 2)
        return nn.functional.gelu(self.convolution(channels_first) + self.skip(channels_first)).transpose(1, 2)


class NormalizedProjectedResidualTemporalCNN(nn.Module):
    """Reduce concatenated inputs inside a CNN, with a GroupNorm-aligned 1x1 skip."""

    def __init__(self, input_width, width, dropout=0.2, hidden_width=None):
        super().__init__()
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8
               for value in (input_width, width)):
            raise ValueError("CNN widths must be integers at least 16 and divisible by eight.")
        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be inside [0,1).")
        hidden_width = 2 * width if hidden_width is None else hidden_width
        if isinstance(hidden_width, bool) or not isinstance(hidden_width, int) or hidden_width < 16 or hidden_width % 8:
            raise ValueError("CNN hidden width must be an integer at least 16 and divisible by eight.")
        self.convolution = nn.Sequential(
            nn.Conv1d(input_width, hidden_width, 3, padding=1), nn.GroupNorm(8, hidden_width),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_width, width, 3, padding=1), nn.GroupNorm(8, width), nn.Dropout(dropout))
        self.skip = nn.Sequential(
            nn.Conv1d(input_width, width, 1, bias=False), nn.GroupNorm(8, width))

    def forward(self, sequence):
        channels_first = sequence.transpose(1, 2)
        return nn.functional.gelu(self.convolution(channels_first) + self.skip(channels_first)).transpose(1, 2)


class IdentityResidualTemporalCNN(nn.Module):
    """Keep the input width through a CNN with an unparameterized shortcut."""

    def __init__(self, width, dropout=0.2, hidden_width=None):
        super().__init__()
        hidden_width = width if hidden_width is None else hidden_width
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8
               for value in (width, hidden_width)):
            raise ValueError("Identity CNN widths must be integers at least 16 and divisible by eight.")
        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be inside [0,1).")
        self.convolution = nn.Sequential(
            nn.Conv1d(width, hidden_width, 3, padding=1), nn.GroupNorm(8, hidden_width),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_width, width, 3, padding=1), nn.GroupNorm(8, width), nn.Dropout(dropout))

    def forward(self, sequence):
        residual = self.convolution(sequence.transpose(1, 2)).transpose(1, 2)
        return nn.functional.gelu(sequence + residual)


class PlainTemporalCNN(nn.Module):
    """Two temporal convolutions, with no identity addition around them."""

    def __init__(self, width, dropout=0.2):
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv1d(width, 2 * width, 3, padding=1), nn.GroupNorm(8, 2 * width),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(2 * width, width, 3, padding=1), nn.GroupNorm(8, width), nn.Dropout(dropout))

    def forward(self, sequence):
        features = self.convolution(sequence.transpose(1, 2)).transpose(1, 2)
        return nn.functional.gelu(features)


class ThreeBranchPianoNet(nn.Module):
    """V9: short/long FFT CNNs and raw FAN CNN, residual CNNs, then BiGRU."""

    architecture = V9_ARCHITECTURE
    model_version = V9_MODEL_VERSION

    def __init__(self, feature_width=384, hidden_size=192, gru_layers=2, dropout=0.2,
                 rnn_backend="auto", long_fft=8192, release_frames=3):
        super().__init__()
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V9 feature width must be an integer at least 16 and divisible by eight.")
        if any(not isinstance(value, int) or value < 1 for value in (hidden_size, gru_layers)):
            raise ValueError("GRU dimensions and layer counts must be positive integers.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long FFT must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, long_fft=long_fft, release_frames=release_frames)
        self.short_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=2048, win_length=2048, hop_length=HOP_LENGTH,
            n_mels=128, f_min=20.0, f_max=8000.0, center=True, pad_mode="constant")
        self.long_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            n_mels=256, f_min=20.0, f_max=8000.0, center=True, pad_mode="constant")
        self.short_encoder = FourierSpectralEncoder(128, feature_width, dropout)
        self.long_encoder = FourierSpectralEncoder(256, feature_width, dropout)
        self.raw_encoder = RawFANEncoder(feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(3 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        self.residual = nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout) for _ in range(3)])
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                                   batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                                   dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self.onset_head = nn.Linear(width, N_NOTES)
        self.frame_head = nn.Linear(width + N_NOTES, N_NOTES)
        self.offset_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        self.pedal_head = nn.Linear(width, 1)
        self.offset_refinement = nn.Sequential(nn.Linear(width + 2 * N_NOTES + 1, hidden_size),
                                               nn.GELU(), nn.Linear(hidden_size, N_NOTES))
        self.threshold_module = PitchFourScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(self.short_mel(wave).clamp_min(0)))
        long = self.long_encoder(torch.log1p(self.long_mel(wave).clamp_min(0)))
        raw = self.raw_encoder(wave)
        features = self.residual(self.fusion(torch.cat((short, long, raw), dim=-1)))
        sequence, _ = self.temporal(features)
        sequence = self.sequence_norm(sequence)
        onset = self.onset_head(sequence)
        frame = self.frame_head(torch.cat((sequence, onset.sigmoid()), dim=-1))
        pedal = self.pedal_head(sequence)
        context = torch.cat((sequence, frame.sigmoid(), onset.sigmoid(), pedal.sigmoid()), dim=-1)
        offset = self.offset_head(sequence) + self.offset_refinement(context)
        return {"frame": frame, "onset": onset, "offset": offset,
                "velocity": self.velocity_head(sequence), "pedal": pedal}

    def learned_thresholds(self):
        return self.threshold_module.export()


class CompactSpectralEncoder(nn.Module):
    """V10 frequency-preserving CNN; ceil pooling retains the highest keys."""

    def __init__(self, bands, input_channels, width, dropout, frequency_pool=(2, 2, 2, 2)):
        super().__init__()
        layers = []
        channels = input_channels
        for output, pool in zip((16, 32, 64, 96), frequency_pool):
            layers.extend((nn.Conv2d(channels, output, 3, padding=1),
                           nn.GroupNorm(8, output), nn.GELU(),
                           nn.MaxPool2d((pool, 1), ceil_mode=True)))
            channels = output
            bands = (bands + pool - 1) // pool
        self.convolution = nn.Sequential(*layers)
        self.projection = nn.Sequential(nn.Linear(channels * bands, width),
                                        nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout))

    def forward(self, spectrum):
        features = self.convolution(spectrum)
        return self.projection(features.permute(0, 3, 1, 2).flatten(2))


class LinearSpectralEncoder(nn.Module):
    """Project each complete spectrum independently, without convolutions or pooling."""

    def __init__(self, bands, width, dropout):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(bands, width), nn.LayerNorm(width),
                                        nn.GELU(), nn.Dropout(dropout))

    def forward(self, spectrum):
        # Match CompactSpectralEncoder's [batch, channel=1, frequency, time]
        # interface while preserving all bins in the per-frame projection.
        return self.projection(spectrum.squeeze(1).transpose(1, 2))


class HarmonicCQTPianoNet(nn.Module):
    """V10: harmonic CQT and long FFT CNNs, residual CNNs, then BiGRU."""

    architecture = V10_ARCHITECTURE
    model_version = V10_MODEL_VERSION

    def __init__(self, feature_width=200, hidden_size=128, gru_layers=2, dropout=0.2,
                 rnn_backend="auto", long_fft=8192, release_frames=3):
        super().__init__()
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V10 feature width must be an integer at least 16 and divisible by eight.")
        if any(not isinstance(value, int) or value < 1 for value in (hidden_size, gru_layers)):
            raise ValueError("GRU dimensions and layer counts must be positive integers.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long FFT must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, long_fft=long_fft, release_frames=release_frames)
        self.cqt = ConstantQ()
        self.harmonic_stack = HarmonicStack(len(self.cqt.frequencies))
        self.cqt_encoder = CompactSpectralEncoder(PIANO_BINS, len(HARMONICS), feature_width, dropout)
        self.long_mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            n_mels=256, f_min=20.0, f_max=8000.0, center=True, pad_mode="constant")
        self.long_encoder = CompactSpectralEncoder(256, 1, feature_width, dropout)
        self._init_sequence(feature_width, hidden_size, gru_layers, dropout, rnn_backend)

    def _init_sequence(self, feature_width, hidden_size, gru_layers, dropout, rnn_backend):
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        self.residual = nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout) for _ in range(3)])
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                                   batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                                   dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self.onset_head = nn.Linear(width, N_NOTES)
        self.frame_head = nn.Linear(width + N_NOTES, N_NOTES)
        self.offset_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        self.pedal_head = nn.Linear(width, 1)
        self.offset_refinement = nn.Sequential(nn.Linear(width + 2 * N_NOTES + 1, hidden_size),
                                               nn.GELU(), nn.Linear(hidden_size, N_NOTES))
        self.threshold_module = PitchFourScoreThresholds()

    def forward(self, wave):
        cqt = self.cqt_encoder(torch.log1p(10 * self.harmonic_stack(self.cqt(wave))))
        long = self.long_encoder(torch.log1p(self.long_mel(wave).clamp_min(0))[:, None])
        features = self.residual(self.fusion(torch.cat((cqt, long), dim=-1)))
        return self._predict_outputs(features)

    def _predict_outputs(self, features):
        sequence, _ = self.temporal(features)
        sequence = self.sequence_norm(sequence)
        onset = self.onset_head(sequence)
        frame = self.frame_head(torch.cat((sequence, onset.sigmoid()), dim=-1))
        pedal = self.pedal_head(sequence)
        context = torch.cat((sequence, frame.sigmoid(), onset.sigmoid(), pedal.sigmoid()), dim=-1)
        offset = self.offset_head(sequence) + self.offset_refinement(context)
        return {"frame": frame, "onset": onset, "offset": offset,
                "velocity": self.velocity_head(sequence), "pedal": pedal}

    def learned_thresholds(self):
        return self.threshold_module.export()


class STFTCQTPianoNet(HarmonicCQTPianoNet):
    """V10.1: short STFT CNN plus harmonic CQT CNN, residual CNNs and BiGRU."""

    architecture = V101_ARCHITECTURE
    model_version = V101_MODEL_VERSION

    def __init__(self, feature_width=200, hidden_size=128, gru_layers=2, dropout=0.2,
                 rnn_backend="auto", short_fft=2048, release_frames=3):
        nn.Module.__init__(self)
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V10.1 feature width must be an integer at least 16 and divisible by eight.")
        if any(not isinstance(value, int) or value < 1 for value in (hidden_size, gru_layers)):
            raise ValueError("GRU dimensions and layer counts must be positive integers.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, release_frames=release_frames)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH, power=1.0,
            center=True, pad_mode="constant")
        # The raw, linearly spaced spectrum has 1025 bins at default settings.
        # Extra pooling at the final stage retains 17 frequency positions.
        self.short_encoder = CompactSpectralEncoder(short_fft // 2 + 1, 1, feature_width,
                                                     dropout, frequency_pool=(2, 2, 2, 8))
        self.cqt = ConstantQ()
        self.harmonic_stack = HarmonicStack(len(self.cqt.frequencies))
        self.cqt_encoder = CompactSpectralEncoder(PIANO_BINS, len(HARMONICS), feature_width, dropout)
        self._init_sequence(feature_width, hidden_size, gru_layers, dropout, rnn_backend)

    def short_spectrum(self, wave):
        # Fixed Hann-window sum scaling matches CQT's amplitude convention.
        # It does not normalize individual audio windows or their loudness.
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self.short_stft(wave.float()) / (self.config["short_fft"] / 2)

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        cqt = self.cqt_encoder(torch.log1p(10 * self.harmonic_stack(self.cqt(wave))))
        features = self.residual(self.fusion(torch.cat((short, cqt), dim=-1)))
        return self._predict_outputs(features)


class STFTFANSustainPianoNet(nn.Module):
    """V11: short STFT and long raw FAN, four BiGRUs, then residual CNN.

    The note heads describe sustain-extended activity. A separate lightweight
    pedal sequence branch predicts pedal activity and the two pedal events.
    """

    architecture = V11_ARCHITECTURE
    model_version = V11_MODEL_VERSION
    note_duration = "sustain_extended"

    def __init__(self, feature_width=384, hidden_size=224, gru_layers=4,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 fan_window=8192, release_frames=3, residual_blocks=1,
                 pedal_hidden_size=64, note_duration="sustain_extended"):
        super().__init__()
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V11 feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V11 GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks, pedal_hidden_size)):
            raise ValueError("GRU layer counts, residual blocks and pedal hidden size must be positive integers.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(fan_window, int) or fan_window < 2048 or fan_window & (fan_window - 1):
            raise ValueError("FAN window must be a power of two, at least 2048 samples.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V11 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, fan_window=fan_window,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           pedal_hidden_size=pedal_hidden_size, note_duration=note_duration)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = CompactSpectralEncoder(
            short_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.raw_encoder = RawFANEncoder(feature_width, dropout, window_size=fan_window)
        self._init_sequence(feature_width, hidden_size, gru_layers, dropout, rnn_backend,
                            residual_blocks, pedal_hidden_size)

    def _init_sequence(self, feature_width, hidden_size, gru_layers, dropout,
                       rnn_backend, residual_blocks, pedal_hidden_size):
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(
            feature_width, hidden_size, num_layers=gru_layers, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn,
            dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        # In V11 the residual convolution follows the complete recurrent stack.
        self.residual = nn.Sequential(*[ResidualTemporalCNN(width, dropout)
                                        for _ in range(residual_blocks)])
        self.pedal_temporal = PortableGRU(
            feature_width, pedal_hidden_size, num_layers=1, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn)
        self.pedal_norm = nn.LayerNorm(2 * pedal_hidden_size)
        self.pedal_head = nn.Linear(2 * pedal_hidden_size, 1)
        self.pedal_onset_head = nn.Linear(2 * pedal_hidden_size, 1)
        self.pedal_offset_head = nn.Linear(2 * pedal_hidden_size, 1)
        self.onset_head = nn.Linear(width, N_NOTES)
        self.frame_head = nn.Linear(width + N_NOTES, N_NOTES)
        self.offset_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        self.offset_refinement = nn.Sequential(
            nn.Linear(width + 2 * N_NOTES + 1, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, N_NOTES))
        self.threshold_module = PitchFiveScoreThresholds()

    def short_spectrum(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self.short_stft(wave.float()) / (self.config["short_fft"] / 2)

    def acoustic_features(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        raw = self.raw_encoder(wave)
        return self.fusion(torch.cat((short, raw), dim=-1))

    def forward(self, wave):
        features = self.acoustic_features(wave)
        sequence, _ = self.temporal(features)
        sequence = self.residual(self.sequence_norm(sequence))
        pedal_sequence, _ = self.pedal_temporal(features)
        pedal_sequence = self.pedal_norm(pedal_sequence)
        pedal = self.pedal_head(pedal_sequence)
        onset = self.onset_head(sequence)
        frame = self.frame_head(torch.cat((sequence, onset.sigmoid()), dim=-1))
        context = torch.cat((sequence, frame.sigmoid(), onset.sigmoid(), pedal.sigmoid()), dim=-1)
        offset = self.offset_head(sequence) + self.offset_refinement(context)
        return {"frame": frame, "onset": onset, "offset": offset,
                "velocity": self.velocity_head(sequence), "pedal": pedal,
                "pedal_onset": self.pedal_onset_head(pedal_sequence),
                "pedal_offset": self.pedal_offset_head(pedal_sequence)}

    def learned_thresholds(self):
        return self.threshold_module.export()


class DualSTFTSustainPianoNet(STFTFANSustainPianoNet):
    """V11.1: short/long STFT CNNs, retaining V11's sustain sequence model."""

    architecture = V111_ARCHITECTURE
    model_version = V111_MODEL_VERSION

    def __init__(self, feature_width=384, hidden_size=224, gru_layers=4,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 pedal_hidden_size=64, note_duration="sustain_extended"):
        nn.Module.__init__(self)
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V11.1 feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V11.1 GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks, pedal_hidden_size)):
            raise ValueError("GRU layer counts, residual blocks and pedal hidden size must be positive integers.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long STFT size must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V11.1 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           pedal_hidden_size=pedal_hidden_size, note_duration=note_duration)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = CompactSpectralEncoder(
            short_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.long_encoder = CompactSpectralEncoder(
            long_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self._init_sequence(feature_width, hidden_size, gru_layers, dropout, rnn_backend,
                            residual_blocks, pedal_hidden_size)

    def long_spectrum(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self.long_stft(wave.float()) / (self.config["long_fft"] / 2)

    def acoustic_features(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        return self.fusion(torch.cat((short, long), dim=-1))


class SplitFANSustainPianoNet(nn.Module):
    """V12: dual STFT CNNs, two BiGRUs, then separate frame and event paths.

    The event FAN receives both recurrent features and a direct short-spectrum
    connection. Pedal events share this path; note durations remain extended
    through sustain, as in V11.
    """

    architecture = V12_ARCHITECTURE
    model_version = V12_MODEL_VERSION
    note_duration = "sustain_extended"

    def __init__(self, feature_width=384, hidden_size=256, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 event_width=768, event_fan_layers=2,
                 note_duration="sustain_extended"):
        super().__init__()
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V12 feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V12 GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks, event_fan_layers)):
            raise ValueError("GRU layer counts, residual blocks and event FAN layers must be positive integers.")
        if not isinstance(event_width, int) or event_width < 4:
            raise ValueError("V12 event width must be an integer at least four.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long STFT size must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V12 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           event_width=event_width, event_fan_layers=event_fan_layers,
                           note_duration=note_duration)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = CompactSpectralEncoder(
            short_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.long_encoder = CompactSpectralEncoder(
            long_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(
            feature_width, hidden_size, num_layers=gru_layers, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn,
            dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self.residual = nn.Sequential(*[ResidualTemporalCNN(width, dropout)
                                        for _ in range(residual_blocks)])
        self.frame_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        event_input_width = width + feature_width
        event_layers = [nn.LayerNorm(event_input_width)]
        for _ in range(event_fan_layers):
            event_layers.extend((FourierAnalysisLayer(event_input_width, event_width),
                                 nn.LayerNorm(event_width), nn.Dropout(dropout)))
            event_input_width = event_width
        self.event_fan = nn.Sequential(*event_layers)
        self.onset_head = nn.Linear(event_width, N_NOTES)
        self.offset_head = nn.Linear(event_width, N_NOTES)
        self.pedal_head = nn.Linear(event_width, 1)
        self.pedal_onset_head = nn.Linear(event_width, 1)
        self.pedal_offset_head = nn.Linear(event_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    @staticmethod
    def _stft_magnitude(stft, wave, fft_size):
        samples = wave.float()
        pad = fft_size // 2
        if getattr(stft, "pad_mode", "constant") == "reflect" and samples.shape[-1] <= pad:
            padded = nn.functional.pad(samples, (pad, pad), mode="constant")
            spec = torch.stft(padded, n_fft=fft_size, hop_length=stft.hop_length,
                              win_length=stft.win_length, window=stft.window,
                              center=False, onesided=True, return_complex=True).abs()
            return spec / pad
        return stft(samples) / pad

    def short_spectrum(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self._stft_magnitude(self.short_stft, wave, self.config["short_fft"])

    def long_spectrum(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self._stft_magnitude(self.long_stft, wave, self.config["long_fft"])

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))
        sequence, _ = self.temporal(features)
        sequence = self.sequence_norm(sequence)
        frame_features = self.residual(sequence)
        event_features = self.event_fan(torch.cat((sequence, short), dim=-1))
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(event_features),
                "offset": self.offset_head(event_features),
                "pedal": self.pedal_head(event_features),
                "pedal_onset": self.pedal_onset_head(event_features),
                "pedal_offset": self.pedal_offset_head(event_features)}

    def learned_thresholds(self):
        return self.threshold_module.export()


class ParallelFANSustainPianoNet(SplitFANSustainPianoNet):
    """V12.1: parallel recurrent/convolutional context before two output paths.

    Both FFT encoders feed the two-layer BiGRU and a parallel residual CNN.
    Their concatenated features are projected before the frame residual path
    and the FAN/temporal-CNN event path. Sustain semantics match V11/V12.
    """

    architecture = V121_ARCHITECTURE
    model_version = V121_MODEL_VERSION

    def __init__(self, feature_width=384, hidden_size=256, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 event_width=256, event_fan_layers=2,
                 note_duration="sustain_extended"):
        # Construct this graph directly rather than initializing and replacing
        # V12 modules, so fresh weights and RNG use belong only to this model.
        nn.Module.__init__(self)
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V12.1 feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V12.1 GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks, event_fan_layers)):
            raise ValueError("GRU layer counts, residual blocks and event FAN layers must be positive integers.")
        if not isinstance(event_width, int) or event_width < 16 or event_width % 8:
            raise ValueError("V12.1 event width must be an integer at least 16 and divisible by eight.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long STFT size must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V12.1 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           event_width=event_width, event_fan_layers=event_fan_layers,
                           note_duration=note_duration)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = CompactSpectralEncoder(
            short_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.long_encoder = CompactSpectralEncoder(
            long_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(
            feature_width, hidden_size, num_layers=gru_layers, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn,
            dropout=dropout if gru_layers > 1 else 0)
        self.sequence_norm = nn.LayerNorm(2 * hidden_size)
        self.parallel_residual = ResidualTemporalCNN(feature_width, dropout)
        self.joint_fusion = nn.Sequential(
            nn.Linear(2 * hidden_size + feature_width, feature_width),
            nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        self.residual = nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                        for _ in range(residual_blocks)])
        self.frame_head = nn.Linear(feature_width, N_NOTES)
        self.velocity_head = nn.Linear(feature_width, N_NOTES)
        event_input_width = feature_width
        event_layers = [nn.LayerNorm(event_input_width)]
        for _ in range(event_fan_layers):
            event_layers.extend((FourierAnalysisLayer(event_input_width, event_width),
                                 nn.LayerNorm(event_width), nn.Dropout(dropout)))
            event_input_width = event_width
        self.event_fan = nn.Sequential(*event_layers)
        self.event_cnn = nn.Sequential(
            nn.Conv1d(event_width, event_width, 3, padding=1),
            nn.GroupNorm(8, event_width), nn.GELU(), nn.Dropout(dropout))
        self.onset_head = nn.Linear(event_width, N_NOTES)
        self.offset_head = nn.Linear(event_width, N_NOTES)
        self.pedal_head = nn.Linear(event_width, 1)
        self.pedal_onset_head = nn.Linear(event_width, 1)
        self.pedal_offset_head = nn.Linear(event_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))
        sequence, _ = self.temporal(features)
        parallel = self.parallel_residual(features)
        joint = self.joint_fusion(torch.cat((self.sequence_norm(sequence), parallel), dim=-1))
        frame_features = self.residual(joint)
        event_features = self.event_fan(joint)
        event_features = self.event_cnn(event_features.transpose(1, 2)).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(event_features),
                "offset": self.offset_head(event_features),
                "pedal": self.pedal_head(event_features),
                "pedal_onset": self.pedal_onset_head(event_features),
                "pedal_offset": self.pedal_offset_head(event_features)}


class SeparateFANSustainPianoNet(SplitFANSustainPianoNet):
    """V12.2: recurrent frames and three task-specific convolutional events.

    Frame/velocity heads read recurrent context alone. The event FAN combines
    that context with an independent residual CNN of the fused FFT features,
    then onset, offset and pedal each receive their own temporal convolution.
    Only the spectrum helpers and sustain semantics are inherited from V12.
    """

    architecture = V122_ARCHITECTURE
    model_version = V122_MODEL_VERSION

    def __init__(self, feature_width=384, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 event_width=192, event_fan_layers=2,
                 note_duration="sustain_extended"):
        # Build only this graph: no older modules are initialized and discarded.
        nn.Module.__init__(self)
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V12.2 feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V12.2 GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks, event_fan_layers)):
            raise ValueError("GRU layer counts, residual blocks and event FAN layers must be positive integers.")
        if not isinstance(event_width, int) or event_width < 16 or event_width % 8:
            raise ValueError("V12.2 event width must be an integer at least 16 and divisible by eight.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long STFT size must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V12.2 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           event_width=event_width, event_fan_layers=event_fan_layers,
                           note_duration=note_duration)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = CompactSpectralEncoder(
            short_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.long_encoder = CompactSpectralEncoder(
            long_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(
            feature_width, hidden_size, num_layers=gru_layers, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn,
            dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self.parallel_residual = ResidualTemporalCNN(feature_width, dropout)
        self.residual = nn.Sequential(*[ResidualTemporalCNN(width, dropout)
                                        for _ in range(residual_blocks)])
        self.frame_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        event_input_width = width + feature_width
        event_layers = [nn.LayerNorm(event_input_width)]
        for _ in range(event_fan_layers):
            event_layers.extend((FourierAnalysisLayer(event_input_width, event_width),
                                 nn.LayerNorm(event_width), nn.Dropout(dropout)))
            event_input_width = event_width
        self.event_fan = nn.Sequential(*event_layers)

        def event_cnn():
            return nn.Sequential(nn.Conv1d(event_width, event_width, 3, padding=1),
                                 nn.GroupNorm(8, event_width), nn.GELU(), nn.Dropout(dropout))

        self.onset_cnn = event_cnn()
        self.offset_cnn = event_cnn()
        self.pedal_cnn = event_cnn()
        self.onset_head = nn.Linear(event_width, N_NOTES)
        self.offset_head = nn.Linear(event_width, N_NOTES)
        self.pedal_head = nn.Linear(event_width, 1)
        self.pedal_onset_head = nn.Linear(event_width, 1)
        self.pedal_offset_head = nn.Linear(event_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))
        sequence, _ = self.temporal(features)
        sequence = self.sequence_norm(sequence)
        frame_features = self.residual(sequence)
        parallel = self.parallel_residual(features)
        event_features = self.event_fan(torch.cat((sequence, parallel), dim=-1)).transpose(1, 2)
        onset_features = self.onset_cnn(event_features).transpose(1, 2)
        offset_features = self.offset_cnn(event_features).transpose(1, 2)
        pedal_features = self.pedal_cnn(event_features).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class SeparateCNNSustainPianoNet(SplitFANSustainPianoNet):
    """V12.10: V12.2 acoustic/recurrent paths with direct event convolutions.

    The normalized recurrent and parallel-CNN features concatenate directly
    into three independent event CNNs. No FAN or shared learned projection
    exists between event_input_norm and those convolutional heads.
    """

    architecture = V1210_ARCHITECTURE
    model_version = V1210_MODEL_VERSION

    def __init__(self, feature_width=384, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 event_width=192,
                 note_duration="sustain_extended"):
        # Build only this graph: no older modules are initialized and discarded.
        nn.Module.__init__(self)
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V12.10 feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V12.10 GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        if not isinstance(event_width, int) or event_width < 16 or event_width % 8:
            raise ValueError("V12.10 event width must be an integer at least 16 and divisible by eight.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long STFT size must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V12.10 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           event_width=event_width,
                           note_duration=note_duration)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = CompactSpectralEncoder(
            short_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.long_encoder = CompactSpectralEncoder(
            long_fft // 2 + 1, 1, feature_width, dropout, frequency_pool=(2, 2, 2, 8))
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(
            feature_width, hidden_size, num_layers=gru_layers, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn,
            dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self.parallel_residual = ResidualTemporalCNN(feature_width, dropout)
        self.residual = nn.Sequential(*[ResidualTemporalCNN(width, dropout)
                                        for _ in range(residual_blocks)])
        self.frame_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        event_input_width = width + feature_width
        self.event_input_norm = nn.LayerNorm(event_input_width)

        def event_cnn():
            return nn.Sequential(nn.Conv1d(event_input_width, event_width, 3, padding=1),
                                 nn.GroupNorm(8, event_width), nn.GELU(), nn.Dropout(dropout))

        self.onset_cnn = event_cnn()
        self.offset_cnn = event_cnn()
        self.pedal_cnn = event_cnn()
        self.onset_head = nn.Linear(event_width, N_NOTES)
        self.offset_head = nn.Linear(event_width, N_NOTES)
        self.pedal_head = nn.Linear(event_width, 1)
        self.pedal_onset_head = nn.Linear(event_width, 1)
        self.pedal_offset_head = nn.Linear(event_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))
        sequence, _ = self.temporal(features)
        sequence = self.sequence_norm(sequence)
        frame_features = self.residual(sequence)
        parallel = self.parallel_residual(features)
        event_features = self.event_input_norm(torch.cat((sequence, parallel), dim=-1)).transpose(1, 2)
        onset_features = self.onset_cnn(event_features).transpose(1, 2)
        offset_features = self.offset_cnn(event_features).transpose(1, 2)
        pedal_features = self.pedal_cnn(event_features).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class LargeSeparateFANSustainPianoNet(SeparateFANSustainPianoNet):
    """V12.3: V12.2's exact graph with all three learned widths enlarged 1.5x."""

    architecture = V123_ARCHITECTURE
    model_version = V123_MODEL_VERSION

    def __init__(self, feature_width=576, hidden_size=336, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 event_width=288, event_fan_layers=2,
                 note_duration="sustain_extended"):
        super().__init__(feature_width=feature_width, hidden_size=hidden_size,
                         gru_layers=gru_layers, dropout=dropout, rnn_backend=rnn_backend,
                         short_fft=short_fft, long_fft=long_fft, release_frames=release_frames,
                         residual_blocks=residual_blocks, event_width=event_width,
                         event_fan_layers=event_fan_layers, note_duration=note_duration)


class PreGRUFANSustainPianoNet(SplitFANSustainPianoNet):
    """V12.4: pre-GRU residual context and a separate FAN context branch.

    Frame/velocity read a plain convolution of recurrent features. Each event
    CNN receives the concatenation of recurrent output and the right-branch
    FAN output; the FAN never reads recurrent features itself.
    """

    architecture = V124_ARCHITECTURE
    model_version = V124_MODEL_VERSION

    @staticmethod
    def _spectral_encoder(bands, width, dropout):
        return CompactSpectralEncoder(bands, 1, width, dropout, frequency_pool=(2, 2, 2, 8))

    def __init__(self, feature_width=576, hidden_size=288, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 event_width=288, event_fan_layers=2,
                 note_duration="sustain_extended"):
        nn.Module.__init__(self)
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError(f"V{self.model_version} feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError(f"V{self.model_version} GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks, event_fan_layers)):
            raise ValueError("GRU layer counts, residual blocks and event FAN layers must be positive integers.")
        if not isinstance(event_width, int) or event_width < 16 or event_width % 8:
            raise ValueError(f"V{self.model_version} event width must be an integer at least 16 and divisible by eight.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long STFT size must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError(f"V{self.model_version} requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           event_width=event_width, event_fan_layers=event_fan_layers,
                           note_duration=note_duration)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = self._spectral_encoder(short_fft // 2 + 1, feature_width, dropout)
        self.long_encoder = self._spectral_encoder(long_fft // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        self.pre_gru_residual = nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                                for _ in range(residual_blocks)])
        self.parallel_residual = ResidualTemporalCNN(feature_width, dropout)
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(
            feature_width, hidden_size, num_layers=gru_layers, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn,
            dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self._init_frame_heads(width, dropout)
        event_input_width = feature_width
        event_layers = [nn.LayerNorm(event_input_width)]
        for _ in range(event_fan_layers):
            event_layers.extend((FourierAnalysisLayer(event_input_width, event_width),
                                 nn.LayerNorm(event_width), nn.Dropout(dropout)))
            event_input_width = event_width
        self.event_fan = nn.Sequential(*event_layers)
        self._init_event_heads(width, event_width, dropout)
        self.threshold_module = PitchFiveScoreThresholds()

    def _init_frame_heads(self, width, dropout):
        self.frame_cnn = nn.Sequential(nn.Conv1d(width, width, 3, padding=1),
                                       nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(dropout))
        self.frame_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)

    def _init_event_heads(self, width, event_width, dropout):
        def event_cnn():
            return nn.Sequential(nn.Conv1d(width + event_width, event_width, 3, padding=1),
                                 nn.GroupNorm(8, event_width), nn.GELU(), nn.Dropout(dropout))

        self.onset_cnn = event_cnn()
        self.offset_cnn = event_cnn()
        self.pedal_cnn = event_cnn()
        self.onset_head = nn.Linear(event_width, N_NOTES)
        self.offset_head = nn.Linear(event_width, N_NOTES)
        self.pedal_head = nn.Linear(event_width, 1)
        self.pedal_onset_head = nn.Linear(event_width, 1)
        self.pedal_offset_head = nn.Linear(event_width, 1)

    def _event_context(self, features):
        return self.event_fan(self.parallel_residual(features))

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))
        sequence, _ = self.temporal(self.pre_gru_residual(features))
        sequence = self.sequence_norm(sequence)
        frame_features = self.frame_cnn(sequence.transpose(1, 2)).transpose(1, 2)
        fan_features = self._event_context(features)
        event_features = torch.cat((sequence, fan_features), dim=-1).transpose(1, 2)
        onset_features = self.onset_cnn(event_features).transpose(1, 2)
        offset_features = self.offset_cnn(event_features).transpose(1, 2)
        pedal_features = self.pedal_cnn(event_features).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class LinearPreGRUFANSustainPianoNet(PreGRUFANSustainPianoNet):
    """V12.5: per-frame linear FFT encoders and a projected residual around FAN."""

    architecture = V125_ARCHITECTURE
    model_version = V125_MODEL_VERSION

    @staticmethod
    def _spectral_encoder(bands, width, dropout):
        return LinearSpectralEncoder(bands, width, dropout)

    def __init__(self, feature_width=608, hidden_size=304, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 event_width=304, event_fan_layers=2,
                 note_duration="sustain_extended"):
        super().__init__(feature_width=feature_width, hidden_size=hidden_size,
                         gru_layers=gru_layers, dropout=dropout, rnn_backend=rnn_backend,
                         short_fft=short_fft, long_fft=long_fft, release_frames=release_frames,
                         residual_blocks=residual_blocks, event_width=event_width,
                         event_fan_layers=event_fan_layers, note_duration=note_duration)
        self.event_skip = nn.Linear(feature_width, event_width, bias=True)

    def _event_context(self, features):
        right = self.parallel_residual(features)
        return self.event_fan(right) + self.event_skip(right)


class DirectLinearHeadFANSustainPianoNet(LinearPreGRUFANSustainPianoNet):
    """V12.6: direct recurrent/event linear heads with a projected FAN residual."""

    architecture = V126_ARCHITECTURE
    model_version = V126_MODEL_VERSION

    def __init__(self, feature_width=672, hidden_size=336, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 event_width=336, event_fan_layers=2,
                 note_duration="sustain_extended"):
        super().__init__(feature_width=feature_width, hidden_size=hidden_size,
                         gru_layers=gru_layers, dropout=dropout, rnn_backend=rnn_backend,
                         short_fft=short_fft, long_fft=long_fft, release_frames=release_frames,
                         residual_blocks=residual_blocks, event_width=event_width,
                         event_fan_layers=event_fan_layers, note_duration=note_duration)

    def _init_frame_heads(self, width, dropout):
        self.frame_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)

    def _init_event_heads(self, width, event_width, dropout):
        event_input = width + event_width
        self.onset_head = nn.Linear(event_input, N_NOTES)
        self.offset_head = nn.Linear(event_input, N_NOTES)
        self.pedal_head = nn.Linear(event_input, 1)
        self.pedal_onset_head = nn.Linear(event_input, 1)
        self.pedal_offset_head = nn.Linear(event_input, 1)

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))
        sequence, _ = self.temporal(self.pre_gru_residual(features))
        sequence = self.sequence_norm(sequence)
        event_features = torch.cat((sequence, self._event_context(features)), dim=-1)
        return {"frame": self.frame_head(sequence),
                "velocity": self.velocity_head(sequence),
                "onset": self.onset_head(event_features),
                "offset": self.offset_head(event_features),
                "pedal": self.pedal_head(event_features),
                "pedal_onset": self.pedal_onset_head(event_features),
                "pedal_offset": self.pedal_offset_head(event_features)}


class DirectCNNHeadSustainPianoNet(SplitFANSustainPianoNet):
    """V12.7: direct recurrent/right-CNN event features, without FAN processing."""

    architecture = V127_ARCHITECTURE
    model_version = V127_MODEL_VERSION

    def __init__(self, feature_width=680, hidden_size=340, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=3, residual_blocks=1,
                 note_duration="sustain_extended"):
        # Reuse the spectrum/threshold helpers without constructing FAN modules.
        nn.Module.__init__(self)
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError(f"V{self.model_version} feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError(f"V{self.model_version} GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1 for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        if not isinstance(short_fft, int) or short_fft < 512 or short_fft & (short_fft - 1):
            raise ValueError("Short STFT size must be a power of two, at least 512.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long STFT size must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError(f"V{self.model_version} requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           note_duration=note_duration)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = LinearSpectralEncoder(short_fft // 2 + 1, feature_width, dropout)
        self.long_encoder = LinearSpectralEncoder(long_fft // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        self.pre_gru_residual = nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                                for _ in range(residual_blocks)])
        self.parallel_residual = ResidualTemporalCNN(feature_width, dropout)
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(
            feature_width, hidden_size, num_layers=gru_layers, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn,
            dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self.frame_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        event_input = width + feature_width
        self.onset_head = nn.Linear(event_input, N_NOTES)
        self.offset_head = nn.Linear(event_input, N_NOTES)
        self.pedal_head = nn.Linear(event_input, 1)
        self.pedal_onset_head = nn.Linear(event_input, 1)
        self.pedal_offset_head = nn.Linear(event_input, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))
        sequence, _ = self.temporal(self.pre_gru_residual(features))
        sequence = self.sequence_norm(sequence)
        right = self.parallel_residual(features)
        event_features = torch.cat((sequence, right), dim=-1)
        return {"frame": self.frame_head(sequence),
                "velocity": self.velocity_head(sequence),
                "onset": self.onset_head(event_features),
                "offset": self.offset_head(event_features),
                "pedal": self.pedal_head(event_features),
                "pedal_onset": self.pedal_onset_head(event_features),
                "pedal_offset": self.pedal_offset_head(event_features)}



class DirectCNNHead10msSustainPianoNet(DirectCNNHeadSustainPianoNet):
    """V12.8: V12.7's graph on a fixed 160-sample (10 ms) prediction grid."""

    architecture = V128_ARCHITECTURE
    model_version = V128_MODEL_VERSION

    def __init__(self, feature_width=680, hidden_size=340, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048,
                 long_fft=8192, release_frames=6, residual_blocks=1,
                 note_duration="sustain_extended", hop_length=V128_HOP_LENGTH):
        if validate_hop_length(hop_length) != V128_HOP_LENGTH:
            raise ValueError("V12.8 requires a fixed 160-sample (10 ms) hop length.")
        super().__init__(feature_width=feature_width, hidden_size=hidden_size,
                         gru_layers=gru_layers, dropout=dropout, rnn_backend=rnn_backend,
                         short_fft=short_fft, long_fft=long_fft, release_frames=release_frames,
                         residual_blocks=residual_blocks, note_duration=note_duration)
        self.short_stft.hop_length = V128_HOP_LENGTH
        self.long_stft.hop_length = V128_HOP_LENGTH
        self.config["hop_length"] = V128_HOP_LENGTH

class LongSTFTDirectCNNHeadSustainPianoNet(SplitFANSustainPianoNet):
    """V12.9: long-STFT input with V12.7 recurrent/right-CNN direct heads."""

    architecture = V129_ARCHITECTURE
    model_version = V129_MODEL_VERSION

    def __init__(self, feature_width=680, hidden_size=340, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", long_fft=8192,
                 release_frames=3, residual_blocks=1,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        # Reuse the spectrum/threshold helpers without constructing either a
        # short-FFT branch or FAN modules.
        nn.Module.__init__(self)
        if validate_hop_length(hop_length) != HOP_LENGTH:
            raise ValueError("V12.9 requires a fixed 320-sample (20 ms) hop length.")
        if not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError(f"V{self.model_version} feature width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError(f"V{self.model_version} GRU hidden size must be at least four and divisible by four.")
        if any(not isinstance(value, int) or value < 1 for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        if not isinstance(long_fft, int) or long_fft < 2048 or long_fft & (long_fft - 1):
            raise ValueError("Long STFT size must be a power of two, at least 2048.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError(f"V{self.model_version} requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, long_fft=long_fft, hop_length=HOP_LENGTH,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           note_duration=note_duration)
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_encoder = LinearSpectralEncoder(long_fft // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))
        self.pre_gru_residual = nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                                for _ in range(residual_blocks)])
        self.parallel_residual = ResidualTemporalCNN(feature_width, dropout)
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        self.temporal = PortableGRU(
            feature_width, hidden_size, num_layers=gru_layers, batch_first=True,
            bidirectional=True, use_cudnn=use_cudnn,
            dropout=dropout if gru_layers > 1 else 0)
        width = 2 * hidden_size
        self.sequence_norm = nn.LayerNorm(width)
        self.frame_head = nn.Linear(width, N_NOTES)
        self.velocity_head = nn.Linear(width, N_NOTES)
        event_input = width + feature_width
        self.onset_head = nn.Linear(event_input, N_NOTES)
        self.offset_head = nn.Linear(event_input, N_NOTES)
        self.pedal_head = nn.Linear(event_input, 1)
        self.pedal_onset_head = nn.Linear(event_input, 1)
        self.pedal_offset_head = nn.Linear(event_input, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(long)
        sequence, _ = self.temporal(self.pre_gru_residual(features))
        sequence = self.sequence_norm(sequence)
        right = self.parallel_residual(features)
        event_features = torch.cat((sequence, right), dim=-1)
        return {"frame": self.frame_head(sequence),
                "velocity": self.velocity_head(sequence),
                "onset": self.onset_head(event_features),
                "offset": self.offset_head(event_features),
                "pedal": self.pedal_head(event_features),
                "pedal_onset": self.pedal_onset_head(event_features),
                "pedal_offset": self.pedal_offset_head(event_features)}


class DualGRUSustainPianoNet(SplitFANSustainPianoNet):
    """V13: independent recurrent frame/event paths with concatenated CNN bypasses."""

    architecture = V13_ARCHITECTURE
    model_version = V13_MODEL_VERSION

    def __init__(self, feature_width=576, hidden_size=256, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048, long_fft=8192,
                 release_frames=3, residual_blocks=1, head_width=256,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        # Inherit only the float32 spectrum and threshold-export helpers.
        nn.Module.__init__(self)
        if validate_hop_length(hop_length) != HOP_LENGTH:
            raise ValueError("V13 requires a fixed 320-sample (20 ms) hop length.")
        for name, value in (("feature", feature_width), ("head", head_width)):
            if not isinstance(value, int) or value < 16 or value % 8:
                raise ValueError(f"V13 {name} width must be an integer at least 16 and divisible by eight.")
        if not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V13 GRU hidden size must be at least four and divisible by four.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        for name, value, minimum in (("Short", short_fft, 512), ("Long", long_fft, 2048)):
            if not isinstance(value, int) or value < minimum or value & (value - 1):
                raise ValueError(f"{name} STFT size must be a power of two, at least {minimum}.")
        if not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V13 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           head_width=head_width, note_duration=note_duration, hop_length=HOP_LENGTH)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = LinearSpectralEncoder(short_fft // 2 + 1, feature_width, dropout)
        self.long_encoder = LinearSpectralEncoder(long_fft // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))

        def residual_path():
            return nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                   for _ in range(residual_blocks)])

        self.left_residual = residual_path()
        self.right_residual = residual_path()
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)

        def recurrent_path():
            return PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                               batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                               dropout=dropout if gru_layers > 1 else 0)

        self.frame_temporal = recurrent_path()
        self.event_temporal = recurrent_path()
        self.frame_norm = nn.LayerNorm(2 * hidden_size)
        self.event_norm = nn.LayerNorm(2 * hidden_size)
        input_width = feature_width + 2 * hidden_size

        def output_cnn():
            return nn.Sequential(nn.Conv1d(input_width, head_width, 3, padding=1),
                                 nn.GroupNorm(8, head_width), nn.GELU(), nn.Dropout(dropout))

        self.frame_cnn = output_cnn()
        self.onset_cnn = output_cnn()
        self.offset_cnn = output_cnn()
        self.pedal_cnn = output_cnn()
        self.frame_head = nn.Linear(head_width, N_NOTES)
        self.velocity_head = nn.Linear(head_width, N_NOTES)
        self.onset_head = nn.Linear(head_width, N_NOTES)
        self.offset_head = nn.Linear(head_width, N_NOTES)
        self.pedal_head = nn.Linear(head_width, 1)
        self.pedal_onset_head = nn.Linear(head_width, 1)
        self.pedal_offset_head = nn.Linear(head_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))
        left = self.left_residual(features)
        right = self.right_residual(features)
        frame_sequence, _ = self.frame_temporal(left)
        event_sequence, _ = self.event_temporal(right)
        frame_context = torch.cat((self.frame_norm(frame_sequence), left), dim=-1).transpose(1, 2)
        event_context = torch.cat((self.event_norm(event_sequence), right), dim=-1).transpose(1, 2)
        frame_features = self.frame_cnn(frame_context).transpose(1, 2)
        onset_features = self.onset_cnn(event_context).transpose(1, 2)
        offset_features = self.offset_cnn(event_context).transpose(1, 2)
        pedal_features = self.pedal_cnn(event_context).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class TripleGRUSustainPianoNet(SplitFANSustainPianoNet):
    """V13.1: independent frame, duration/pedal and onset recurrent paths."""

    architecture = V131_ARCHITECTURE
    model_version = V131_MODEL_VERSION

    def __init__(self, feature_width=512, hidden_size=192, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048, long_fft=8192,
                 release_frames=3, residual_blocks=1, head_width=256,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        # Inherit spectrum/export helpers, without constructing an older recognizer.
        nn.Module.__init__(self)
        if validate_hop_length(hop_length) != HOP_LENGTH:
            raise ValueError("V13.1 requires a fixed 320-sample (20 ms) hop length.")
        for name, value in (("feature", feature_width), ("head", head_width)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8:
                raise ValueError(f"V13.1 {name} width must be an integer at least 16 and divisible by eight.")
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V13.1 GRU hidden size must be at least four and divisible by four.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        for name, value, minimum in (("Short", short_fft, 512), ("Long", long_fft, 2048)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum or value & (value - 1):
                raise ValueError(f"{name} STFT size must be a power of two, at least {minimum}.")
        if isinstance(release_frames, bool) or not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V13.1 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           head_width=head_width, note_duration=note_duration, hop_length=HOP_LENGTH)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = LinearSpectralEncoder(short_fft // 2 + 1, feature_width, dropout)
        self.long_encoder = LinearSpectralEncoder(long_fft // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))

        def residual_path():
            return nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                   for _ in range(residual_blocks)])

        self.frame_residual = residual_path()
        self.duration_residual = residual_path()
        self.onset_residual = residual_path()
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)

        def recurrent_path():
            return PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                               batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                               dropout=dropout if gru_layers > 1 else 0)

        self.frame_temporal = recurrent_path()
        self.duration_temporal = recurrent_path()
        self.onset_temporal = recurrent_path()
        self.frame_norm = nn.LayerNorm(2 * hidden_size)
        self.duration_norm = nn.LayerNorm(2 * hidden_size)
        self.onset_norm = nn.LayerNorm(2 * hidden_size)
        input_width = feature_width + 2 * hidden_size

        def output_cnn():
            return nn.Sequential(nn.Conv1d(input_width, head_width, 3, padding=1),
                                 nn.GroupNorm(8, head_width), nn.GELU(), nn.Dropout(dropout))

        self.frame_cnn = output_cnn()
        self.onset_cnn = output_cnn()
        self.offset_cnn = output_cnn()
        self.pedal_cnn = output_cnn()
        self.frame_head = nn.Linear(head_width, N_NOTES)
        self.velocity_head = nn.Linear(head_width, N_NOTES)
        self.onset_head = nn.Linear(head_width, N_NOTES)
        self.offset_head = nn.Linear(head_width, N_NOTES)
        self.pedal_head = nn.Linear(head_width, 1)
        self.pedal_onset_head = nn.Linear(head_width, 1)
        self.pedal_offset_head = nn.Linear(head_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))

        def context(residual, temporal, norm):
            local = residual(features)
            sequence, _ = temporal(local)
            return torch.cat((norm(sequence), local), dim=-1).transpose(1, 2)

        frame_context = context(self.frame_residual, self.frame_temporal, self.frame_norm)
        duration_context = context(self.duration_residual, self.duration_temporal, self.duration_norm)
        onset_context = context(self.onset_residual, self.onset_temporal, self.onset_norm)
        frame_features = self.frame_cnn(frame_context).transpose(1, 2)
        onset_features = self.onset_cnn(onset_context).transpose(1, 2)
        offset_features = self.offset_cnn(duration_context).transpose(1, 2)
        pedal_features = self.pedal_cnn(duration_context).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class FourGRUNoBypassSustainPianoNet(SplitFANSustainPianoNet):
    """V13.4: four independent GRUs, with pedal/offset sharing one residual CNN output."""

    architecture = V134_ARCHITECTURE
    model_version = V134_MODEL_VERSION

    def __init__(self, feature_width=512, hidden_size=192, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048, long_fft=8192,
                 release_frames=3, residual_blocks=1, head_width=288,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        # Inherit spectrum/export helpers, without constructing an older recognizer.
        nn.Module.__init__(self)
        if validate_hop_length(hop_length) != HOP_LENGTH:
            raise ValueError("V13.4 requires a fixed 320-sample (20 ms) hop length.")
        for name, value in (("feature", feature_width), ("head", head_width)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8:
                raise ValueError(f"V13.4 {name} width must be an integer at least 16 and divisible by eight.")
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V13.4 GRU hidden size must be at least four and divisible by four.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        for name, value, minimum in (("Short", short_fft, 512), ("Long", long_fft, 2048)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum or value & (value - 1):
                raise ValueError(f"{name} STFT size must be a power of two, at least {minimum}.")
        if isinstance(release_frames, bool) or not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V13.4 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           head_width=head_width, note_duration=note_duration, hop_length=HOP_LENGTH)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = LinearSpectralEncoder(short_fft // 2 + 1, feature_width, dropout)
        self.long_encoder = LinearSpectralEncoder(long_fft // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))

        def residual_path():
            return nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                   for _ in range(residual_blocks)])

        self.frame_residual = residual_path()
        self.duration_residual = residual_path()
        self.onset_residual = residual_path()
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)

        def recurrent_path():
            return PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                               batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                               dropout=dropout if gru_layers > 1 else 0)

        self.frame_temporal = recurrent_path()
        self.pedal_temporal = recurrent_path()
        self.offset_temporal = recurrent_path()
        self.onset_temporal = recurrent_path()
        self.frame_norm = nn.LayerNorm(2 * hidden_size)
        self.pedal_norm = nn.LayerNorm(2 * hidden_size)
        self.offset_norm = nn.LayerNorm(2 * hidden_size)
        self.onset_norm = nn.LayerNorm(2 * hidden_size)
        input_width = 2 * hidden_size

        def output_cnn():
            return nn.Sequential(nn.Conv1d(input_width, head_width, 3, padding=1),
                                 nn.GroupNorm(8, head_width), nn.GELU(), nn.Dropout(dropout))

        self.frame_cnn = output_cnn()
        self.onset_cnn = output_cnn()
        self.offset_cnn = output_cnn()
        self.pedal_cnn = output_cnn()
        self.frame_head = nn.Linear(head_width, N_NOTES)
        self.velocity_head = nn.Linear(head_width, N_NOTES)
        self.onset_head = nn.Linear(head_width, N_NOTES)
        self.offset_head = nn.Linear(head_width, N_NOTES)
        self.pedal_head = nn.Linear(head_width, 1)
        self.pedal_onset_head = nn.Linear(head_width, 1)
        self.pedal_offset_head = nn.Linear(head_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))

        frame_local = self.frame_residual(features)
        # Compute once so pedal and offset receive identical features/dropout masks.
        duration_local = self.duration_residual(features)
        onset_local = self.onset_residual(features)

        def context(local, temporal, norm):
            sequence, _ = temporal(local)
            return norm(sequence).transpose(1, 2)

        frame_context = context(frame_local, self.frame_temporal, self.frame_norm)
        pedal_context = context(duration_local, self.pedal_temporal, self.pedal_norm)
        offset_context = context(duration_local, self.offset_temporal, self.offset_norm)
        onset_context = context(onset_local, self.onset_temporal, self.onset_norm)
        frame_features = self.frame_cnn(frame_context).transpose(1, 2)
        onset_features = self.onset_cnn(onset_context).transpose(1, 2)
        offset_features = self.offset_cnn(offset_context).transpose(1, 2)
        pedal_features = self.pedal_cnn(pedal_context).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class SingleSTFTFourGRUSustainPianoNet(SplitFANSustainPianoNet):
    """V13.5: four independent GRUs, with pedal/offset sharing one residual CNN output."""

    architecture = V135_ARCHITECTURE
    model_version = V135_MODEL_VERSION
    cnn_block_type = ResidualTemporalCNN

    def __init__(self, feature_width=512, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", fft_size=4096,
                 release_frames=3, residual_blocks=1, head_width=288,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        # Inherit spectrum/export helpers, without constructing an older recognizer.
        nn.Module.__init__(self)
        if validate_hop_length(hop_length) != HOP_LENGTH:
            raise ValueError(f"V{self.model_version} requires a fixed 320-sample (20 ms) hop length.")
        for name, value in (("feature", feature_width), ("head", head_width)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8:
                raise ValueError(f"V{self.model_version} {name} width must be an integer at least 16 and divisible by eight.")
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError(f"V{self.model_version} GRU hidden size must be at least four and divisible by four.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        if isinstance(fft_size, bool) or not isinstance(fft_size, int) or fft_size != 4096:
            raise ValueError(f"V{self.model_version} requires one fixed 4096-sample STFT.")
        if isinstance(release_frames, bool) or not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError(f"V{self.model_version} requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, fft_size=fft_size,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           head_width=head_width, note_duration=note_duration, hop_length=HOP_LENGTH)
        self.stft = torchaudio.transforms.Spectrogram(
            n_fft=fft_size, win_length=fft_size, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.encoder = LinearSpectralEncoder(fft_size // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))

        def residual_path():
            return nn.Sequential(*[self.cnn_block_type(feature_width, dropout)
                                   for _ in range(residual_blocks)])

        self.frame_residual = residual_path()
        self.duration_residual = residual_path()
        self.onset_residual = residual_path()
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)

        def recurrent_path():
            return PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                               batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                               dropout=dropout if gru_layers > 1 else 0)

        self.frame_temporal = recurrent_path()
        self.pedal_temporal = recurrent_path()
        self.offset_temporal = recurrent_path()
        self.onset_temporal = recurrent_path()
        self.frame_norm = nn.LayerNorm(2 * hidden_size)
        self.pedal_norm = nn.LayerNorm(2 * hidden_size)
        self.offset_norm = nn.LayerNorm(2 * hidden_size)
        self.onset_norm = nn.LayerNorm(2 * hidden_size)
        input_width = 2 * hidden_size

        def output_cnn():
            return nn.Sequential(nn.Conv1d(input_width, head_width, 3, padding=1),
                                 nn.GroupNorm(8, head_width), nn.GELU(), nn.Dropout(dropout))

        self.frame_cnn = output_cnn()
        self.onset_cnn = output_cnn()
        self.offset_cnn = output_cnn()
        self.pedal_cnn = output_cnn()
        self.frame_head = nn.Linear(head_width, N_NOTES)
        self.velocity_head = nn.Linear(head_width, N_NOTES)
        self.onset_head = nn.Linear(head_width, N_NOTES)
        self.offset_head = nn.Linear(head_width, N_NOTES)
        self.pedal_head = nn.Linear(head_width, 1)
        self.pedal_onset_head = nn.Linear(head_width, 1)
        self.pedal_offset_head = nn.Linear(head_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def spectrum(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self.stft(wave.float()) / (self.config["fft_size"] / 2)

    def forward(self, wave):
        encoded = self.encoder(torch.log1p(10 * self.spectrum(wave))[:, None])
        features = self.fusion(encoded)

        frame_local = self.frame_residual(features)
        # Compute once so pedal and offset receive identical features/dropout masks.
        duration_local = self.duration_residual(features)
        onset_local = self.onset_residual(features)

        def context(local, temporal, norm):
            sequence, _ = temporal(local)
            return norm(sequence).transpose(1, 2)

        frame_context = context(frame_local, self.frame_temporal, self.frame_norm)
        pedal_context = context(duration_local, self.pedal_temporal, self.pedal_norm)
        offset_context = context(duration_local, self.offset_temporal, self.offset_norm)
        onset_context = context(onset_local, self.onset_temporal, self.onset_norm)
        frame_features = self.frame_cnn(frame_context).transpose(1, 2)
        onset_features = self.onset_cnn(onset_context).transpose(1, 2)
        offset_features = self.offset_cnn(offset_context).transpose(1, 2)
        pedal_features = self.pedal_cnn(pedal_context).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class SingleSTFTPlainCNNFourGRUSustainPianoNet(SingleSTFTFourGRUSustainPianoNet):
    """V13.6: V13.5 routing with plain pre-GRU CNN stacks, without identity additions."""

    architecture = V136_ARCHITECTURE
    model_version = V136_MODEL_VERSION
    cnn_block_type = PlainTemporalCNN


class SingleSTFTIndependentCNNFourGRUSustainPianoNet(SingleSTFTFourGRUSustainPianoNet):
    """V13.7: independent residual CNN and recurrent paths for all four tasks."""

    architecture = V137_ARCHITECTURE
    model_version = V137_MODEL_VERSION
    cnn_block_type = ResidualTemporalCNN

    def __init__(self, feature_width=512, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", fft_size=4096,
                 release_frames=3, residual_blocks=1, head_width=288,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        super().__init__(feature_width=feature_width, hidden_size=hidden_size,
                         gru_layers=gru_layers, dropout=dropout, rnn_backend=rnn_backend,
                         fft_size=fft_size, release_frames=release_frames,
                         residual_blocks=residual_blocks, head_width=head_width,
                         note_duration=note_duration, hop_length=hop_length)
        # Reuse one constructed stack for pedal, then add an independently
        # initialized offset stack. No shared/unused duration module is retained.
        self.pedal_residual = self.duration_residual
        del self.duration_residual
        self.offset_residual = nn.Sequential(*[
            self.cnn_block_type(feature_width, dropout) for _ in range(residual_blocks)])

    def forward(self, wave):
        encoded = self.encoder(torch.log1p(10 * self.spectrum(wave))[:, None])
        features = self.fusion(encoded)

        def task_features(path):
            local = getattr(self, path + "_residual")(features)
            sequence, _ = getattr(self, path + "_temporal")(local)
            context = getattr(self, path + "_norm")(sequence).transpose(1, 2)
            return getattr(self, path + "_cnn")(context).transpose(1, 2)

        frame_features = task_features("frame")
        pedal_features = task_features("pedal")
        offset_features = task_features("offset")
        onset_features = task_features("onset")
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class LogMelIndependentCNNFourGRUSustainPianoNet(SingleSTFTFourGRUSustainPianoNet):
    """V13.8: independent residual CNN and recurrent paths for all four tasks."""

    architecture = V138_ARCHITECTURE
    model_version = V138_MODEL_VERSION
    cnn_block_type = ResidualTemporalCNN

    def __init__(self, feature_width=512, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", fft_size=4096,
                 release_frames=3, residual_blocks=1, head_width=288,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        super().__init__(feature_width=feature_width, hidden_size=hidden_size,
                         gru_layers=gru_layers, dropout=dropout, rnn_backend=rnn_backend,
                         fft_size=fft_size, release_frames=release_frames,
                         residual_blocks=residual_blocks, head_width=head_width,
                         note_duration=note_duration, hop_length=hop_length)
        del self.encoder
        del self.fusion
        self.mel = torchaudio.transforms.MelScale(n_mels=feature_width,
            sample_rate=SAMPLE_RATE, f_min=27.5, f_max=8000.,
            n_stft=2049, norm="slaney", mel_scale="slaney")
        if (self.mel.fb.amax(dim=0) == 0).any():
            raise ValueError("Mel configuration contains empty filters; reduce feature width.")
        # Reuse one constructed stack for pedal, then add an independently
        # initialized offset stack. No shared/unused duration module is retained.
        self.pedal_residual = self.duration_residual
        del self.duration_residual
        self.offset_residual = nn.Sequential(*[
            self.cnn_block_type(feature_width, dropout) for _ in range(residual_blocks)])

    def forward(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            features = torch.log1p(10 * self.mel(self.spectrum(wave))).transpose(1, 2)

        def task_features(path):
            local = getattr(self, path + "_residual")(features)
            sequence, _ = getattr(self, path + "_temporal")(local)
            context = getattr(self, path + "_norm")(sequence).transpose(1, 2)
            return getattr(self, path + "_cnn")(context).transpose(1, 2)

        frame_features = task_features("frame")
        pedal_features = task_features("pedal")
        offset_features = task_features("offset")
        onset_features = task_features("onset")
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class DualLogMelIndependentCNNFourGRUSustainPianoNet(SplitFANSustainPianoNet):
    """V14: dual log-mel inputs, reduction inside four independent CNN/GRU paths."""

    architecture = V14_ARCHITECTURE
    model_version = V14_MODEL_VERSION
    linear_readout = False
    stft_pad_mode = "constant"
    # Prediction grid in samples; V16.1 overrides it with the 10 ms grid.
    default_hop_length = HOP_LENGTH

    def __init__(self, feature_width=512, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048, long_fft=8192,
                 short_mels=None, long_mels=None, release_frames=3, residual_blocks=1,
                 head_width=288, note_duration="sustain_extended", hop_length=None):
        # Construct exactly this recognizer, without a discarded older frontend.
        nn.Module.__init__(self)
        hop_length = self.default_hop_length if hop_length is None else hop_length
        if validate_hop_length(hop_length) != self.default_hop_length:
            raise ValueError("V14 requires a fixed 320-sample (20 ms) hop length." if self.default_hop_length == HOP_LENGTH
                             else f"V{self.model_version} requires a fixed {self.default_hop_length}-sample hop length.")
        widths = (("feature", feature_width),) if self.linear_readout else (
            ("feature", feature_width), ("head", head_width))
        for name, value in widths:
            if isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8:
                raise ValueError(f"V14 {name} width must be an integer at least 16 and divisible by eight.")
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V14 GRU hidden size must be at least four and divisible by four.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        for name, value, minimum in (("Short", short_fft, 512), ("Long", long_fft, 2048)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum or value & (value - 1):
                raise ValueError(f"{name} STFT size must be a power of two, at least {minimum}.")
        if short_fft >= long_fft:
            raise ValueError("V14 short FFT must be smaller than its long FFT.")
        short_mels = feature_width if short_mels is None else short_mels
        long_mels = feature_width if long_mels is None else long_mels
        for name, value in (("short_mels", short_mels), ("long_mels", long_mels)):
            if isinstance(value, bool) or not isinstance(value, int) or value != feature_width:
                raise ValueError(f"V14 {name} must equal feature_width.")
        if isinstance(release_frames, bool) or not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V14 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           short_mels=short_mels, long_mels=long_mels,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           head_width=head_width, note_duration=note_duration,
                           hop_length=self.default_hop_length)
        if self.linear_readout:
            self.config.pop("head_width")
        for branch, fft_size, bands in (("short", short_fft, short_mels), ("long", long_fft, long_mels)):
            setattr(self, branch + "_stft", torchaudio.transforms.Spectrogram(
                n_fft=fft_size, win_length=fft_size, hop_length=self.default_hop_length,
                power=1.0, center=True, pad_mode=self.stft_pad_mode))
            self.add_frequency_scale(branch, fft_size, bands)

        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        task_width = self.task_feature_width(feature_width)
        recurrent_width = 2 * hidden_size
        for path in ("frame", "pedal", "offset", "onset"):
            encoder = self.make_task_encoder(2 * feature_width, task_width, dropout, residual_blocks)
            setattr(self, path + "_residual", encoder)
            setattr(self, path + "_temporal", PortableGRU(task_width, hidden_size,
                num_layers=gru_layers, batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                dropout=dropout if gru_layers > 1 else 0))
            if not self.linear_readout:
                setattr(self, path + "_norm", nn.LayerNorm(recurrent_width))
                setattr(self, path + "_cnn", nn.Sequential(
                    nn.Conv1d(recurrent_width, head_width, 3, padding=1),
                    nn.GroupNorm(8, head_width), nn.GELU(), nn.Dropout(dropout)))
        readout_width = recurrent_width if self.linear_readout else head_width
        for head in ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset"):
            setattr(self, head + "_head", nn.Linear(readout_width, 1 if head.startswith("pedal") else N_NOTES))
        self.threshold_module = PitchFiveScoreThresholds()

    def add_frequency_scale(self, branch, fft_size, bands):
        mel = torchaudio.transforms.MelScale(n_mels=bands, sample_rate=SAMPLE_RATE,
            f_min=27.5, f_max=8000., n_stft=fft_size // 2 + 1,
            norm="slaney", mel_scale="slaney")
        if (mel.fb.amax(dim=0) == 0).any():
            raise ValueError(f"V14 {branch} mel configuration contains empty filters; reduce feature width.")
        setattr(self, branch + "_mel", mel)

    def make_task_encoder(self, input_width, width, dropout, residual_blocks):
        blocks = [self.make_input_cnn(input_width, width, dropout)]
        blocks.extend(ResidualTemporalCNN(width, dropout) for _ in range(residual_blocks - 1))
        return nn.Sequential(*blocks)

    def make_input_cnn(self, input_width, width, dropout):
        return InputProjectedResidualTemporalCNN(input_width, width, dropout)

    def task_feature_width(self, feature_width):
        return feature_width

    def frontend(self, wave):
        """Return short-then-long log-mel features on the shared frame grid."""
        with torch.autocast(device_type=wave.device.type, enabled=False):
            short = torch.log1p(10 * self.short_mel(self.short_spectrum(wave)))
            long = torch.log1p(10 * self.long_mel(self.long_spectrum(wave)))
            return torch.cat((short, long), dim=1).transpose(1, 2)

    def task_context(self, path, features):
        local = getattr(self, path + "_residual")(features)
        sequence, _ = getattr(self, path + "_temporal")(local)
        if self.linear_readout:
            return sequence
        context = getattr(self, path + "_norm")(sequence).transpose(1, 2)
        return getattr(self, path + "_cnn")(context).transpose(1, 2)

    def forward(self, wave):
        features = self.frontend(wave)
        frame = self.task_context("frame", features)
        pedal = self.task_context("pedal", features)
        offset = self.task_context("offset", features)
        onset = self.task_context("onset", features)
        return {"frame": self.frame_head(frame), "velocity": self.velocity_head(frame),
                "onset": self.onset_head(onset), "offset": self.offset_head(offset),
                "pedal": self.pedal_head(pedal), "pedal_onset": self.pedal_onset_head(pedal),
                "pedal_offset": self.pedal_offset_head(pedal)}


class CoordinatedDualLogMelFourGRUSustainPianoNet(DualLogMelIndependentCNNFourGRUSustainPianoNet):
    """V14.2: V14 acoustic paths with acyclic offset and frame correction."""

    architecture = V142_ARCHITECTURE
    model_version = V142_MODEL_VERSION
    coordination_policy = "detached_cross_task_residual_v1"
    correction_prefixes = ("offset_refine_", "frame_refine_")

    def __init__(self, feature_width=512, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048, long_fft=8192,
                 short_mels=None, long_mels=None, release_frames=3, residual_blocks=1,
                 head_width=288, note_duration="sustain_extended", hop_length=None,
                 offset_refine_width=128, frame_refine_hidden=128,
                 coordination_policy="detached_cross_task_residual_v1"):
        if not self.linear_readout and (isinstance(offset_refine_width, bool)
                or not isinstance(offset_refine_width, int) or offset_refine_width < 16
                or offset_refine_width % 8):
            raise ValueError("V14.2 offset correction width must be at least 16 and divisible by eight.")
        if (isinstance(frame_refine_hidden, bool) or not isinstance(frame_refine_hidden, int)
                or frame_refine_hidden < 4 or frame_refine_hidden % 4):
            raise ValueError("V14.2 frame correction hidden size must be at least four and divisible by four.")
        if coordination_policy != self.coordination_policy:
            raise ValueError("V14.2 requires detached_cross_task_residual_v1 coordination.")
        super().__init__(feature_width, hidden_size, gru_layers, dropout, rnn_backend,
                         short_fft, long_fft, short_mels, long_mels, release_frames,
                         residual_blocks, head_width, note_duration, hop_length)
        if not self.linear_readout:
            self.config["offset_refine_width"] = offset_refine_width
        self.config.update(frame_refine_hidden=frame_refine_hidden,
                           coordination_policy=coordination_policy)
        if self.linear_readout:
            correction_width = 2 * hidden_size + 2 * N_NOTES + 3
        else:
            self.offset_refine_cnn = nn.Sequential(
                nn.Conv1d(head_width + 2 * N_NOTES + 3, offset_refine_width, 3, padding=1),
                nn.GroupNorm(8, offset_refine_width), nn.GELU(), nn.Dropout(dropout))
            correction_width = offset_refine_width
        self.offset_refine_head = nn.Linear(correction_width, N_NOTES)
        self.frame_refine_temporal = PortableGRU(3 * N_NOTES + 3, frame_refine_hidden,
            num_layers=1, batch_first=True, bidirectional=True,
            use_cudnn=self.frame_temporal.use_cudnn, dropout=0.)
        if not self.linear_readout:
            self.frame_refine_norm = nn.LayerNorm(2 * frame_refine_hidden)
            self.frame_refine_dropout = nn.Dropout(dropout)
        self.frame_refine_head = nn.Linear(2 * frame_refine_hidden, N_NOTES)
        self.reset_corrections()

    def reset_corrections(self):
        """Make both residual corrections initially equal zero."""
        for head in (self.offset_refine_head, self.frame_refine_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def initialize_from_v14(self, source_model):
        """Copy exactly matching V14 weights; training state is deliberately excluded."""
        if getattr(source_model, "architecture", None) != V14_ARCHITECTURE:
            raise ValueError("--init-v14 requires an original V14 checkpoint, not another architecture.")
        base_config = {key: value for key, value in self.config.items()
                       if key not in ("offset_refine_width", "frame_refine_hidden", "coordination_policy")}
        base_config["architecture"] = V14_ARCHITECTURE
        source_config = model_config(source_model)
        if source_config != base_config:
            differences = sorted(key for key in set(base_config) | set(source_config)
                                 if base_config.get(key) != source_config.get(key))
            raise ValueError("--init-v14 requires matching V14 acoustic configuration; differing fields: "
                             + ", ".join(differences))
        state = source_model.state_dict()
        result = self.load_state_dict(state, strict=False)
        expected_missing = {key for key in self.state_dict() if key.startswith(self.correction_prefixes)}
        if set(result.missing_keys) != expected_missing or result.unexpected_keys:
            raise ValueError("V14 checkpoint weights do not exactly match V14.2's acoustic paths.")
        self.reset_corrections()

    def forward(self, wave):
        features = self.frontend(wave)
        frame = self.task_context("frame", features)
        pedal = self.task_context("pedal", features)
        offset = self.task_context("offset", features)
        onset = self.task_context("onset", features)
        raw_frame = self.frame_head(frame)
        raw_offset = self.offset_head(offset)
        onset_logits = self.onset_head(onset)
        pedal_logits = {name: getattr(self, name + "_head")(pedal)
                        for name in ("pedal", "pedal_onset", "pedal_offset")}

        # Predictions from other tasks are evidence, not routes for their losses.
        onset_cue = onset_logits.sigmoid().detach()
        pedal_cue = torch.cat(tuple(value.sigmoid().detach() for value in pedal_logits.values()), dim=-1)
        offset_input = torch.cat((offset, raw_frame.sigmoid().detach(), onset_cue, pedal_cue), dim=-1)
        if not self.linear_readout:
            offset_input = self.offset_refine_cnn(offset_input.transpose(1, 2)).transpose(1, 2)
        final_offset = raw_offset + self.offset_refine_head(offset_input)

        frame_input = torch.cat((raw_frame.sigmoid(), onset_cue,
                                 final_offset.sigmoid().detach(), pedal_cue), dim=-1)
        frame_context, _ = self.frame_refine_temporal(frame_input)
        if not self.linear_readout:
            frame_context = self.frame_refine_dropout(self.frame_refine_norm(frame_context))
        final_frame = raw_frame + self.frame_refine_head(frame_context)
        return {"frame": final_frame, "velocity": self.velocity_head(frame),
                "onset": onset_logits, "offset": final_offset, **pedal_logits}


class LogFrequencyScale(nn.Module):
    """Fixed unit-area triangular filters on a geometric grid shared by both FFTs."""

    def __init__(self, fft_size, freq_bins):
        super().__init__()
        high = SAMPLE_RATE / 2
        ratio = (high / 27.5) ** (1 / (freq_bins - 1))
        centers = torch.linspace(0, 1, freq_bins, dtype=torch.float64)
        centers = 27.5 * (high / 27.5) ** centers
        df = SAMPLE_RATE / fft_size
        distance = torch.arange(fft_size // 2 + 1, dtype=torch.float64)[:, None] * df - centers
        left = (centers * (1 - 1 / ratio)).clamp_min(df)
        right = (centers * (ratio - 1)).clamp_min(df)
        triangles = (1 - torch.where(distance < 0, -distance / left, distance / right)).clamp_min(0)
        self.register_buffer("fb", (triangles / triangles.sum(dim=0)).float())

    def forward(self, magnitude):
        return torch.matmul(self.fb.T, magnitude)


class NormalizedResidual2DBlock(nn.Module):
    def __init__(self, inputs, outputs, dropout, pool=True):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, outputs)
        self.skip = (nn.Identity() if inputs == outputs else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, bias=False), nn.GroupNorm(8, outputs)))
        self.dropout = nn.Dropout(dropout)
        self.pool = nn.AvgPool2d((2, 1)) if pool else nn.Identity()

    def forward(self, x):
        main = self.dropout(nn.functional.gelu(self.norm1(self.conv1(x))))
        main = self.dropout(self.norm2(self.conv2(main)))
        return self.pool(nn.functional.gelu(main + self.skip(x)))


class FrequencyBandNorm(nn.BatchNorm1d):
    """FP32 per-(channel, frequency-bin) normalization across batch and time."""

    def __init__(self, channels: int, freq_bins: int, momentum: float = 0.01):
        super().__init__(channels * freq_bins, momentum=momentum)
        self.in_channels = channels
        self.freq_bins = freq_bins

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        batch, channels, bins, frames = spectrogram.shape
        with torch.autocast(device_type=spectrogram.device.type, enabled=False):
            flat = spectrogram.float().reshape(batch, channels * bins, frames)
            if self.training and batch * frames <= 1:
                normalized = nn.functional.batch_norm(
                    flat, self.running_mean, self.running_var, self.weight, self.bias,
                    training=False, momentum=self.momentum, eps=self.eps)
            else:
                normalized = super().forward(flat)
        return normalized.reshape(batch, channels, bins, frames).to(dtype=spectrogram.dtype)


class Task2DCNNBackbone(nn.Module):
    def __init__(self, freq_bins, channels, feature_width, dropout, band_norm=False):
        super().__init__()
        if band_norm:
            self.freq_norm = FrequencyBandNorm(2, freq_bins)
        self.stages = nn.Sequential(*(NormalizedResidual2DBlock(inputs, outputs, dropout)
            for inputs, outputs in zip((2, *channels[:-1]), channels)))
        self.projection = nn.Sequential(nn.Linear(channels[-1] * (freq_bins // 16), feature_width),
            nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))

    def forward(self, spectrogram):
        if hasattr(self, "freq_norm"):
            spectrogram = self.freq_norm(spectrogram)
        grid = self.stages(spectrogram)
        return self.projection(grid.permute(0, 3, 1, 2).flatten(2))


class DualLogFreq2DCNNCoordinatedPianoNet(CoordinatedDualLogMelFourGRUSustainPianoNet):
    """V15: four independent time-frequency pyramids and coordinated recurrent outputs."""

    architecture = V15_ARCHITECTURE
    model_version = V15_MODEL_VERSION
    log_scale = 10.0
    band_norm = False

    def __init__(self, freq_bins=256, cnn2d_channels=V15_CNN_CHANNELS[V15_ARCHITECTURE], **kwargs):
        if type(freq_bins) is not int or freq_bins < 16 or freq_bins % 16:
            raise ValueError("V15 frequency bins must be a positive multiple of 16.")
        if (not isinstance(cnn2d_channels, (list, tuple)) or len(cnn2d_channels) != 4
                or any(type(c) is not int or c < 8 or c % 8 for c in cnn2d_channels)):
            raise ValueError("V15 requires four positive CNN channel counts divisible by eight.")
        if kwargs.get("residual_blocks", 1) != 1:
            raise ValueError("V15 uses a fixed four-stage residual CNN.")
        self.freq_bins = freq_bins
        self.cnn2d_channels = tuple(cnn2d_channels)
        super().__init__(**kwargs)
        for field in ("short_mels", "long_mels", "residual_blocks"):
            self.config.pop(field)
        self.config.update(freq_bins=freq_bins, cnn2d_channels=list(self.cnn2d_channels))

    def add_frequency_scale(self, branch, fft_size, bands):
        setattr(self, branch + "_scale", LogFrequencyScale(fft_size, self.freq_bins))

    def make_task_encoder(self, input_width, width, dropout, residual_blocks):
        return Task2DCNNBackbone(self.freq_bins, self.cnn2d_channels, width, dropout,
                                 band_norm=self.band_norm)

    def frontend(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            short = torch.log1p(self.log_scale * self.short_scale(self.short_spectrum(wave)))
            long = torch.log1p(self.log_scale * self.long_scale(self.long_spectrum(wave)))
            return torch.stack((short, long), dim=1)

    def orthogonal_convolutions(self):
        return tuple(getattr(self, name + "_residual").stages[0].conv2
                     for name in ("frame", "pedal", "offset", "onset"))

    def initialize_from_v14(self, source_model):
        raise ValueError(f"V{self.model_version} initialization is version-isolated; use compatible V{self.model_version} weights.")


class DualLogFreq2DCNNLinearCoordinatedPianoNet(DualLogFreq2DCNNCoordinatedPianoNet):
    """V15.2: wider 2D encoders and linear readouts from the recurrent states."""

    architecture = V152_ARCHITECTURE
    model_version = V152_MODEL_VERSION
    linear_readout = True

    def __init__(self, freq_bins=256, cnn2d_channels=V15_CNN_CHANNELS[V152_ARCHITECTURE], **kwargs):
        for field in ("head_width", "offset_refine_width"):
            if field in kwargs:
                raise ValueError(f"V15.2 derives its linear readout dimensions from the GRU: {field} is unsupported.")
        super().__init__(freq_bins, cnn2d_channels, **kwargs)


class RefinedDualLogFreq2DCNNCoordinatedPianoNet(DualLogFreq2DCNNCoordinatedPianoNet):
    """V15.3: reflect-padded 2048/4096 log-freq frontend, per-band normalization, and onset-velocity coordination."""

    architecture = V153_ARCHITECTURE
    model_version = V153_MODEL_VERSION
    stft_pad_mode = "reflect"
    log_scale = 10000.0
    band_norm = True
    velocity_from_onset = True
    coordination_policy = "detached_velocity_onset_offset_frame_residual_v1"
    correction_prefixes = ("onset_refine_", "offset_refine_", "frame_refine_")

    def __init__(self, freq_bins=256, cnn2d_channels=V15_CNN_CHANNELS[V153_ARCHITECTURE],
                 short_fft=2048, long_fft=4096, onset_refine_hidden=128,
                 coordination_policy="detached_velocity_onset_offset_frame_residual_v1", **kwargs):
        if (isinstance(onset_refine_hidden, bool) or not isinstance(onset_refine_hidden, int)
                or onset_refine_hidden < 4 or onset_refine_hidden % 4):
            raise ValueError("V15.3 onset correction hidden size must be at least four and divisible by four.")
        if coordination_policy != self.coordination_policy:
            raise ValueError(f"V15.3 requires {self.coordination_policy} coordination.")
        super().__init__(freq_bins=freq_bins, cnn2d_channels=cnn2d_channels,
                         short_fft=short_fft, long_fft=long_fft,
                         coordination_policy=coordination_policy, **kwargs)
        self.config["onset_refine_hidden"] = onset_refine_hidden
        dropout = self.config["dropout"]
        self.onset_refine_temporal = PortableGRU(
            2 * N_NOTES, onset_refine_hidden, num_layers=1, batch_first=True,
            bidirectional=True, use_cudnn=self.onset_temporal.use_cudnn, dropout=0.)
        self.onset_refine_norm = nn.LayerNorm(2 * onset_refine_hidden)
        self.onset_refine_dropout = nn.Dropout(dropout)
        self.onset_refine_head = nn.Linear(2 * onset_refine_hidden, N_NOTES)
        self.reset_corrections()

    def reset_corrections(self):
        super().reset_corrections()
        if hasattr(self, "onset_refine_head"):
            nn.init.zeros_(self.onset_refine_head.weight)
            nn.init.zeros_(self.onset_refine_head.bias)

    def acoustic_features(self, wave):
        return self.frontend(wave)

    def forward(self, wave):
        features = self.acoustic_features(wave)
        frame = self.task_context("frame", features)
        pedal = self.task_context("pedal", features)
        offset = self.task_context("offset", features)
        onset = self.task_context("onset", features)
        raw_frame = self.frame_head(frame)
        raw_offset = self.offset_head(offset)
        raw_onset = self.onset_head(onset)
        velocity_logits = self.velocity_head(onset)
        pedal_logits = {name: getattr(self, name + "_head")(pedal)
                        for name in ("pedal", "pedal_onset", "pedal_offset")}

        raw_onset_prob = raw_onset.sigmoid()
        velocity_cue = velocity_logits.sigmoid().detach()
        onset_input = torch.cat((raw_onset_prob, torch.sqrt(raw_onset_prob + 1e-6) * velocity_cue), dim=-1)
        onset_context, _ = self.onset_refine_temporal(onset_input)
        onset_context = self.onset_refine_dropout(self.onset_refine_norm(onset_context))
        final_onset = raw_onset + self.onset_refine_head(onset_context)

        onset_cue = final_onset.sigmoid().detach()
        pedal_cue = torch.cat(tuple(value.sigmoid().detach() for value in pedal_logits.values()), dim=-1)
        offset_input = torch.cat((offset, raw_frame.sigmoid().detach(), onset_cue, pedal_cue), dim=-1)
        offset_input = self.offset_refine_cnn(offset_input.transpose(1, 2)).transpose(1, 2)
        final_offset = raw_offset + self.offset_refine_head(offset_input)

        frame_input = torch.cat((raw_frame.sigmoid(), onset_cue,
                                 final_offset.sigmoid().detach(), pedal_cue), dim=-1)
        frame_context, _ = self.frame_refine_temporal(frame_input)
        frame_context = self.frame_refine_dropout(self.frame_refine_norm(frame_context))
        final_frame = raw_frame + self.frame_refine_head(frame_context)
        return {"frame": final_frame, "velocity": velocity_logits,
                "onset": final_onset, "offset": final_offset, **pedal_logits}


class V16FrequencyEncoder(nn.Module):
    """Shared V16 acoustic encoder: frequency-preserving stem, frequency self-attention,
    and 88 learned key queries that read each key's fundamental and partials."""

    def __init__(self, freq_bins, stem_channels, attention_width, heads, layers, dropout):
        super().__init__()
        first, second = stem_channels
        self.freq_norm = FrequencyBandNorm(2, freq_bins)
        self.stem = nn.Sequential(
            NormalizedResidual2DBlock(2, first, dropout, pool=False),
            NormalizedResidual2DBlock(first, second, dropout, pool=True))
        self.tokens = freq_bins // 2
        self.heads = heads
        self.token_projection = nn.Linear(second, attention_width)
        self.position = nn.Parameter(torch.zeros(self.tokens, attention_width))
        nn.init.normal_(self.position, std=0.02)
        self.frequency_attention = nn.ModuleList(nn.TransformerEncoderLayer(
            attention_width, heads, 2 * attention_width, dropout, activation="gelu",
            batch_first=True, norm_first=True) for _ in range(layers))
        self.frequency_norm = nn.LayerNorm(attention_width)
        self.key_queries = nn.Parameter(torch.zeros(N_NOTES, attention_width))
        nn.init.normal_(self.key_queries, std=0.02)
        # Per-head prior: all heads but the last are harmonic-guided; the last head is open (0.0)
        # so it can read broadband hammer attacks and resonance. The learnable part is a
        # zero-initialised delta, so weight decay never erodes the fixed harmonic prior.
        guided = self.harmonic_bias(freq_bins)
        prior = torch.stack([guided] * (heads - 1) + [torch.zeros_like(guided)]) if heads > 1 else guided[None]
        self.register_buffer("harmonic_prior", prior)
        self.key_bias_delta = nn.Parameter(torch.zeros_like(prior))
        self.query_norm = nn.LayerNorm(attention_width)
        self.query = nn.Linear(attention_width, attention_width)
        self.key_value = nn.Linear(attention_width, 2 * attention_width)
        self.key_output = nn.Linear(attention_width, attention_width)
        self.key_dropout = nn.Dropout(dropout)
        self.key_feedforward = nn.Sequential(
            nn.LayerNorm(attention_width), nn.Linear(attention_width, 2 * attention_width),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * attention_width, attention_width),
            nn.Dropout(dropout))

    @staticmethod
    def harmonic_bias(freq_bins, harmonics=8, width=1.0, floor=-3.5, decay=0.3):
        """Additive attention prior: each key starts near its fundamental and partials 2–8.
        A soft floor keeps gradients alive on bins outside the partials."""
        position = torch.linspace(0, 1, freq_bins, dtype=torch.float64)
        log_centers = math.log2(27.5) + position * math.log2(SAMPLE_RATE / 2 / 27.5)
        token_log = log_centers.reshape(-1, 2).mean(dim=1)
        pitches = torch.arange(LOW_NOTE, HIGH_NOTE + 1, dtype=torch.float64)
        fundamental = math.log2(440.0) + (pitches - 69) / 12
        best = torch.full((N_NOTES, len(token_log)), floor, dtype=torch.float64)
        for harmonic in range(1, harmonics + 1):
            partial = fundamental + math.log2(harmonic)
            valid = (2 ** partial < SAMPLE_RATE / 2)[:, None]
            semitones = 12 * (token_log[None, :] - partial[:, None])
            score = -semitones.square() / (2 * width ** 2) - decay * (harmonic - 1)
            best = torch.where(valid, torch.maximum(best, score), best)
        return best.clamp_min(floor).float()

    def forward(self, spectrogram):
        grid = self.stem(self.freq_norm(spectrogram))                 # B, C, F/2, T
        batch, _, tokens, frames = grid.shape
        tokens_seq = self.token_projection(grid.permute(0, 3, 2, 1).reshape(batch * frames, tokens, -1))
        tokens_seq = tokens_seq + self.position
        for layer in self.frequency_attention:
            tokens_seq = layer(tokens_seq)
        tokens_seq = self.frequency_norm(tokens_seq)

        width = tokens_seq.shape[-1]
        head_width = width // self.heads
        rows = tokens_seq.shape[0]
        query = self.query(self.query_norm(self.key_queries)).reshape(1, N_NOTES, self.heads, head_width)
        query = query.expand(rows, -1, -1, -1).transpose(1, 2)
        key, value = self.key_value(tokens_seq).reshape(rows, tokens, 2, self.heads, head_width).unbind(2)
        bias = (self.harmonic_prior + self.key_bias_delta).to(query.dtype)[None]
        attended = nn.functional.scaled_dot_product_attention(
            query, key.transpose(1, 2), value.transpose(1, 2), attn_mask=bias,
            dropout_p=self.key_dropout.p if self.training else 0.)
        keys = self.key_queries + self.key_dropout(self.key_output(attended.transpose(1, 2).reshape(rows, N_NOTES, width)))
        keys = keys + self.key_feedforward(keys)
        keys = keys.reshape(batch, frames, N_NOTES, width)
        summary = tokens_seq.mean(dim=1).reshape(batch, frames, width)
        return keys, summary


class V16KeyReadout(nn.Module):
    """Task-specific readout of the shared per-key tokens into one frame vector for its BiGRU."""

    def __init__(self, attention_width, key_width, feature_width, dropout):
        super().__init__()
        self.key_projection = nn.Linear(attention_width, key_width)
        self.projection = nn.Sequential(
            nn.Linear(N_NOTES * key_width + attention_width, feature_width),
            nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))

    def forward(self, encoded):
        keys, summary = encoded[0], encoded[1]
        per_key = self.key_projection(keys).flatten(2)
        return self.projection(torch.cat((per_key, summary), dim=-1))


class KeyQueryDualLogFreqCoordinatedPianoNet(RefinedDualLogFreq2DCNNCoordinatedPianoNet):
    """V16: V15.3's dual log-frequency input, decoder, GRUs and coordination with a shared
    frequency-attention encoder and 88 learned key queries in place of four 2D CNN pyramids.

    ``cnn2d_channels`` is (stem 1, stem 2, attention width, per-key readout width)."""

    architecture = V16_ARCHITECTURE
    model_version = V16_MODEL_VERSION
    attention_heads = 4
    attention_layers = 2

    def __init__(self, freq_bins=256, cnn2d_channels=V15_CNN_CHANNELS[V16_ARCHITECTURE], **kwargs):
        if not isinstance(cnn2d_channels, (list, tuple)) or len(cnn2d_channels) != 4:
            raise ValueError("V16 requires (stem, stem, attention width, key width) channel counts.")
        if cnn2d_channels[2] % self.attention_heads:
            raise ValueError("V16 attention width must be divisible by its four attention heads.")
        self.v16_dims = tuple(cnn2d_channels)
        super().__init__(freq_bins=freq_bins, cnn2d_channels=cnn2d_channels, **kwargs)
        stem_a, stem_b, attention_width, _ = self.v16_dims
        self.encoder = V16FrequencyEncoder(freq_bins, (stem_a, stem_b), attention_width,
                                           self.attention_heads, self.attention_layers,
                                           self.config["dropout"])
        self.config.update(attention_heads=self.attention_heads, attention_layers=self.attention_layers)

    @classmethod
    def from_config(cls, attention_heads=4, attention_layers=2, **config):
        if attention_heads != cls.attention_heads or attention_layers != cls.attention_layers:
            raise ValueError("V16 uses four attention heads and two frequency-attention layers.")
        return cls(**config)

    def make_task_encoder(self, input_width, width, dropout, residual_blocks):
        _, _, attention_width, key_width = self.v16_dims
        return V16KeyReadout(attention_width, key_width, width, dropout)

    def acoustic_features(self, wave):
        return self.encoder(self.frontend(wave))

    def orthogonal_convolutions(self):
        raise ValueError("V16 has one shared encoder; orthogonal per-task regularization does not apply.")


class V161TransientStem(nn.Module):
    """V16.1 onset/velocity transient stem on [short log spectrum, its frame difference].

    Two pooled residual blocks take 256 bands to 64; a 1x1 conv squeezes to 16 channels, so
    each frame gives a 1,024-wide vector. The fusion ends in a zero-initialised Linear, so a
    fresh V16.1 starts on the V16 onset path while the LayerNorm still receives gradients."""

    def __init__(self, freq_bins, feature_width, dropout, channels=(16, 32), out_channels=16):
        super().__init__()
        first, second = channels
        self.freq_norm = FrequencyBandNorm(2, freq_bins)
        self.blocks = nn.Sequential(
            NormalizedResidual2DBlock(2, first, dropout, pool=True),
            NormalizedResidual2DBlock(first, second, dropout, pool=True))
        self.squeeze = nn.Conv2d(second, out_channels, 1)
        width = out_channels * (freq_bins // 4)
        self.fusion = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(width, feature_width))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    @staticmethod
    def transient_input(short):
        """Stack the short log spectrum (B, F, T) with its time difference; frame 0 has delta 0."""
        delta = torch.zeros_like(short)
        delta[..., 1:] = short[..., 1:] - short[..., :-1]
        return torch.stack((short, delta), dim=1)

    def forward(self, short):
        grid = self.squeeze(self.blocks(self.freq_norm(self.transient_input(short))))  # B, C, F/4, T
        batch, _, _, frames = grid.shape
        return self.fusion(grid.permute(0, 3, 1, 2).reshape(batch, frames, -1))


class TransientKeyQueryPianoNet(KeyQueryDualLogFreqCoordinatedPianoNet):
    """V16.1: V16 on a 10 ms grid with an 8192-point long STFT, a dedicated onset/velocity
    transient stem added before the onset BiGRU, and a more strongly regularised pedal branch."""

    architecture = V161_ARCHITECTURE
    model_version = V161_MODEL_VERSION
    default_hop_length = V128_HOP_LENGTH

    def __init__(self, freq_bins=256, cnn2d_channels=V15_CNN_CHANNELS[V161_ARCHITECTURE],
                 long_fft=V161_LONG_FFT, release_frames=V161_RELEASE_FRAMES,
                 pedal_dropout=V161_PEDAL_DROPOUT, **kwargs):
        if (isinstance(pedal_dropout, bool) or not isinstance(pedal_dropout, (int, float))
                or not .35 <= pedal_dropout <= .4):
            raise ValueError("V16.1 pedal dropout must be between 0.35 and 0.4.")
        super().__init__(freq_bins=freq_bins, cnn2d_channels=cnn2d_channels, long_fft=long_fft,
                         release_frames=release_frames, **kwargs)
        self.config["pedal_dropout"] = float(pedal_dropout)
        self.transient = V161TransientStem(freq_bins, self.config["feature_width"], self.config["dropout"])
        for module in (*self.pedal_residual.modules(), *self.pedal_cnn.modules()):
            if isinstance(module, nn.Dropout):
                module.p = float(pedal_dropout)
        if self.pedal_temporal.num_layers > 1:
            self.pedal_temporal.dropout = float(pedal_dropout)

    @classmethod
    def from_config(cls, attention_heads=4, attention_layers=2, **config):
        if attention_heads != cls.attention_heads or attention_layers != cls.attention_layers:
            raise ValueError("V16.1 uses four attention heads and two frequency-attention layers.")
        return cls(**config)

    def acoustic_features(self, wave):
        spectrogram = self.frontend(wave)
        keys, summary = self.encoder(spectrogram)
        return keys, summary, spectrogram[:, 0]

    def task_context(self, path, features):
        if path != "onset":
            return super().task_context(path, features)
        local = self.onset_residual(features) + self.transient(features[2])
        sequence, _ = self.onset_temporal(local)
        context = self.onset_norm(sequence).transpose(1, 2)
        return self.onset_cnn(context).transpose(1, 2)

class NarrowOrthogonalCoordinatedPianoNet(CoordinatedDualLogMelFourGRUSustainPianoNet):
    """V14.3: narrower first task CNNs; soft filter orthogonality is training-only."""

    architecture = V143_ARCHITECTURE
    model_version = V143_MODEL_VERSION

    def __init__(self, feature_width=512, cnn_hidden_width=None, **kwargs):
        resolved = 3 * feature_width // 2 if cnn_hidden_width is None else cnn_hidden_width
        if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 16 or resolved % 8:
            raise ValueError("V14.3 CNN hidden width must be at least 16 and divisible by eight; set --cnn-hidden-width explicitly for other feature widths.")
        self._cnn_hidden_width = resolved
        super().__init__(feature_width=feature_width, **kwargs)
        self.config["cnn_hidden_width"] = resolved

    def make_input_cnn(self, input_width, width, dropout):
        return InputProjectedResidualTemporalCNN(input_width, width, dropout, self._cnn_hidden_width)

    def orthogonal_convolutions(self):
        """Only the first kernel-3 filter bank per task; no cross-task constraint."""
        return tuple(getattr(self, path + "_residual")[0].convolution[0]
                     for path in ("frame", "pedal", "offset", "onset"))

    def initialize_from_v14(self, source_model):
        raise ValueError("V14.3 has narrower CNNs; start fresh or initialize from compatible V14.3 weights.")


class OrthogonalCoordinatedPianoNet(NarrowOrthogonalCoordinatedPianoNet):
    """V14.4: restored first-CNN width, with training-only filter regularization."""

    architecture = V144_ARCHITECTURE
    model_version = V144_MODEL_VERSION

    def __init__(self, feature_width=512, cnn_hidden_width=None, **kwargs):
        resolved = 2 * feature_width if cnn_hidden_width is None else cnn_hidden_width
        if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 16 or resolved % 8:
            raise ValueError("V14.4 CNN hidden width must be at least 16 and divisible by eight.")
        super().__init__(feature_width=feature_width, cnn_hidden_width=resolved, **kwargs)

    def initialize_from_v14(self, source_model):
        raise ValueError("V14.4 initialization is version-isolated; start fresh or use compatible V14.4 weights.")


class IdentityOrthogonalCoordinatedPianoNet(OrthogonalCoordinatedPianoNet):
    """V14.5: wide CNN identity shortcuts with coordinated duration outputs."""

    architecture = V145_ARCHITECTURE
    model_version = V145_MODEL_VERSION

    def __init__(self, feature_width=512, cnn_hidden_width=None, task_width=None,
                 residual_skip="identity", **kwargs):
        if isinstance(feature_width, bool) or not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V14.5 feature width must be an integer at least 16 and divisible by eight.")
        resolved = 2 * feature_width
        if task_width is not None and (isinstance(task_width, bool) or not isinstance(task_width, int)
                                       or task_width != resolved):
            raise ValueError("V14.5 task_width must equal twice feature_width for identity residuals.")
        if residual_skip != "identity":
            raise ValueError("V14.5 requires the identity residual skip policy.")
        super().__init__(feature_width=feature_width, cnn_hidden_width=cnn_hidden_width, **kwargs)
        self.config.update(task_width=resolved, residual_skip="identity")

    def task_feature_width(self, feature_width):
        return 2 * feature_width

    def make_input_cnn(self, input_width, width, dropout):
        if input_width != width:
            raise ValueError("V14.5 identity residual input and output widths must match.")
        return IdentityResidualTemporalCNN(width, dropout, self._cnn_hidden_width)

    def initialize_from_v14(self, source_model):
        raise ValueError("V14.5 initialization is version-isolated; start fresh or use compatible V14.5 weights.")


class NormalizedSkipOrthogonalCoordinatedPianoNet(OrthogonalCoordinatedPianoNet):
    """V14.6: 1024->1024->512 task CNNs with GroupNorm-aligned 1x1 skip projections."""

    architecture = V146_ARCHITECTURE
    model_version = V146_MODEL_VERSION

    def __init__(self, feature_width=512, cnn_hidden_width=None,
                 residual_skip="normalized_projected", **kwargs):
        if isinstance(feature_width, bool) or not isinstance(feature_width, int) or feature_width < 16 or feature_width % 8:
            raise ValueError("V14.6 feature width must be an integer at least 16 and divisible by eight.")
        if residual_skip != "normalized_projected":
            raise ValueError("V14.6 requires the normalized_projected residual skip policy.")
        super().__init__(feature_width=feature_width, cnn_hidden_width=cnn_hidden_width, **kwargs)
        self.config.update(residual_skip="normalized_projected")

    def make_input_cnn(self, input_width, width, dropout):
        return NormalizedProjectedResidualTemporalCNN(input_width, width, dropout, self._cnn_hidden_width)

    def initialize_from_v14(self, source_model):
        raise ValueError("V14.6 initialization is version-isolated; start fresh or use compatible V14.6 weights.")


class SingleLogMelProjectedCNNFourGRUSustainPianoNet(DualLogMelIndependentCNNFourGRUSustainPianoNet):
    """V14.1: one wide log-mel input with V14's projected residual task paths."""

    architecture = V141_ARCHITECTURE
    model_version = V141_MODEL_VERSION

    def __init__(self, feature_width=512, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", fft_size=4096, mel_bands=None,
                 release_frames=3, residual_blocks=1,
                 head_width=288, note_duration="sustain_extended", hop_length=HOP_LENGTH):
        # Construct exactly this recognizer, without a discarded older frontend.
        nn.Module.__init__(self)
        if validate_hop_length(hop_length) != HOP_LENGTH:
            raise ValueError("V14.1 requires a fixed 320-sample (20 ms) hop length.")
        for name, value in (("feature", feature_width), ("head", head_width)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8:
                raise ValueError(f"V14.1 {name} width must be an integer at least 16 and divisible by eight.")
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V14.1 GRU hidden size must be at least four and divisible by four.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        if isinstance(fft_size, bool) or not isinstance(fft_size, int) or fft_size != 4096:
            raise ValueError("V14.1 requires one fixed 4096-sample STFT.")
        mel_bands = 2 * feature_width if mel_bands is None else mel_bands
        if isinstance(mel_bands, bool) or not isinstance(mel_bands, int) or mel_bands != 2 * feature_width:
            raise ValueError("V14.1 mel_bands must equal twice feature_width.")
        if isinstance(release_frames, bool) or not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V14.1 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, fft_size=fft_size, mel_bands=mel_bands,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           head_width=head_width, note_duration=note_duration, hop_length=HOP_LENGTH)
        self.stft = torchaudio.transforms.Spectrogram(
            n_fft=fft_size, win_length=fft_size, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.mel = torchaudio.transforms.MelScale(n_mels=mel_bands, sample_rate=SAMPLE_RATE,
            f_min=27.5, f_max=8000., n_stft=fft_size // 2 + 1,
            norm="slaney", mel_scale="slaney")
        if (self.mel.fb.amax(dim=0) == 0).any():
            raise ValueError("V14.1 mel configuration contains empty filters; reduce feature width.")

        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)
        for path in ("frame", "pedal", "offset", "onset"):
            residual = [InputProjectedResidualTemporalCNN(2 * feature_width, feature_width, dropout)]
            residual.extend(ResidualTemporalCNN(feature_width, dropout) for _ in range(residual_blocks - 1))
            setattr(self, path + "_residual", nn.Sequential(*residual))
            setattr(self, path + "_temporal", PortableGRU(feature_width, hidden_size,
                num_layers=gru_layers, batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                dropout=dropout if gru_layers > 1 else 0))
            setattr(self, path + "_norm", nn.LayerNorm(2 * hidden_size))
            setattr(self, path + "_cnn", nn.Sequential(
                nn.Conv1d(2 * hidden_size, head_width, 3, padding=1),
                nn.GroupNorm(8, head_width), nn.GELU(), nn.Dropout(dropout)))
        for head in ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset"):
            setattr(self, head + "_head", nn.Linear(head_width, 1 if head.startswith("pedal") else N_NOTES))
        self.threshold_module = PitchFiveScoreThresholds()

    def spectrum(self, wave):
        """Amplitude-scaled float32 STFT, including under mixed precision."""
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self.stft(wave.float()) / (self.config["fft_size"] / 2)

    def frontend(self, wave):
        """Compute one shared log-mel timeline for all four independent tasks."""
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return torch.log1p(10 * self.mel(self.spectrum(wave))).transpose(1, 2)


class TripleGRUNoBypassSustainPianoNet(SplitFANSustainPianoNet):
    """V13.3: three independent recurrent paths with direct normalized GRU context."""

    architecture = V133_ARCHITECTURE
    model_version = V133_MODEL_VERSION

    def __init__(self, feature_width=512, hidden_size=224, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", short_fft=2048, long_fft=8192,
                 release_frames=3, residual_blocks=1, head_width=288,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        # Inherit spectrum/export helpers, without constructing an older recognizer.
        nn.Module.__init__(self)
        if validate_hop_length(hop_length) != HOP_LENGTH:
            raise ValueError("V13.3 requires a fixed 320-sample (20 ms) hop length.")
        for name, value in (("feature", feature_width), ("head", head_width)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8:
                raise ValueError(f"V13.3 {name} width must be an integer at least 16 and divisible by eight.")
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V13.3 GRU hidden size must be at least four and divisible by four.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        for name, value, minimum in (("Short", short_fft, 512), ("Long", long_fft, 2048)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum or value & (value - 1):
                raise ValueError(f"{name} STFT size must be a power of two, at least {minimum}.")
        if isinstance(release_frames, bool) or not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V13.3 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, short_fft=short_fft, long_fft=long_fft,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           head_width=head_width, note_duration=note_duration, hop_length=HOP_LENGTH)
        self.short_stft = torchaudio.transforms.Spectrogram(
            n_fft=short_fft, win_length=short_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.long_stft = torchaudio.transforms.Spectrogram(
            n_fft=long_fft, win_length=long_fft, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.short_encoder = LinearSpectralEncoder(short_fft // 2 + 1, feature_width, dropout)
        self.long_encoder = LinearSpectralEncoder(long_fft // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(2 * feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))

        def residual_path():
            return nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                   for _ in range(residual_blocks)])

        self.frame_residual = residual_path()
        self.duration_residual = residual_path()
        self.onset_residual = residual_path()
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)

        def recurrent_path():
            return PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                               batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                               dropout=dropout if gru_layers > 1 else 0)

        self.frame_temporal = recurrent_path()
        self.duration_temporal = recurrent_path()
        self.onset_temporal = recurrent_path()
        self.frame_norm = nn.LayerNorm(2 * hidden_size)
        self.duration_norm = nn.LayerNorm(2 * hidden_size)
        self.onset_norm = nn.LayerNorm(2 * hidden_size)
        input_width = 2 * hidden_size

        def output_cnn():
            return nn.Sequential(nn.Conv1d(input_width, head_width, 3, padding=1),
                                 nn.GroupNorm(8, head_width), nn.GELU(), nn.Dropout(dropout))

        self.frame_cnn = output_cnn()
        self.onset_cnn = output_cnn()
        self.offset_cnn = output_cnn()
        self.pedal_cnn = output_cnn()
        self.frame_head = nn.Linear(head_width, N_NOTES)
        self.velocity_head = nn.Linear(head_width, N_NOTES)
        self.onset_head = nn.Linear(head_width, N_NOTES)
        self.offset_head = nn.Linear(head_width, N_NOTES)
        self.pedal_head = nn.Linear(head_width, 1)
        self.pedal_onset_head = nn.Linear(head_width, 1)
        self.pedal_offset_head = nn.Linear(head_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def forward(self, wave):
        short = self.short_encoder(torch.log1p(10 * self.short_spectrum(wave))[:, None])
        long = self.long_encoder(torch.log1p(10 * self.long_spectrum(wave))[:, None])
        features = self.fusion(torch.cat((short, long), dim=-1))

        def context(residual, temporal, norm):
            local = residual(features)
            sequence, _ = temporal(local)
            return norm(sequence).transpose(1, 2)

        frame_context = context(self.frame_residual, self.frame_temporal, self.frame_norm)
        duration_context = context(self.duration_residual, self.duration_temporal, self.duration_norm)
        onset_context = context(self.onset_residual, self.onset_temporal, self.onset_norm)
        frame_features = self.frame_cnn(frame_context).transpose(1, 2)
        onset_features = self.onset_cnn(onset_context).transpose(1, 2)
        offset_features = self.offset_cnn(duration_context).transpose(1, 2)
        pedal_features = self.pedal_cnn(duration_context).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


class SingleSTFTTripleGRUSustainPianoNet(SplitFANSustainPianoNet):
    """V13.2: one 4096-sample spectrum and three independent recurrent paths."""

    architecture = V132_ARCHITECTURE
    model_version = V132_MODEL_VERSION

    def __init__(self, feature_width=512, hidden_size=192, gru_layers=2,
                 dropout=0.2, rnn_backend="auto", fft_size=4096,
                 release_frames=3, residual_blocks=1, head_width=256,
                 note_duration="sustain_extended", hop_length=HOP_LENGTH):
        # Inherit spectrum/export helpers, without constructing an older recognizer.
        nn.Module.__init__(self)
        if validate_hop_length(hop_length) != HOP_LENGTH:
            raise ValueError("V13.2 requires a fixed 320-sample (20 ms) hop length.")
        for name, value in (("feature", feature_width), ("head", head_width)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 16 or value % 8:
                raise ValueError(f"V13.2 {name} width must be an integer at least 16 and divisible by eight.")
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 4 or hidden_size % 4:
            raise ValueError("V13.2 GRU hidden size must be at least four and divisible by four.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (gru_layers, residual_blocks)):
            raise ValueError("GRU layer counts and residual blocks must be positive integers.")
        if isinstance(fft_size, bool) or not isinstance(fft_size, int) or fft_size != 4096:
            raise ValueError("V13.2 requires one fixed 4096-sample STFT.")
        if isinstance(release_frames, bool) or not isinstance(release_frames, int) or release_frames < 2:
            raise ValueError("Release persistence must be at least two frames.")
        if not 0 <= dropout < 1 or rnn_backend not in ("auto", "native", "cudnn"):
            raise ValueError("Dropout must be inside [0,1); RNN backend must be auto, native or cudnn.")
        if note_duration != self.note_duration:
            raise ValueError("V13.2 requires sustain_extended note targets; key-release checkpoints are incompatible.")
        self.config = dict(architecture=self.architecture, feature_width=feature_width,
                           hidden_size=hidden_size, gru_layers=gru_layers, dropout=dropout,
                           rnn_backend=rnn_backend, fft_size=fft_size,
                           release_frames=release_frames, residual_blocks=residual_blocks,
                           head_width=head_width, note_duration=note_duration, hop_length=HOP_LENGTH)
        self.stft = torchaudio.transforms.Spectrogram(
            n_fft=fft_size, win_length=fft_size, hop_length=HOP_LENGTH,
            power=1.0, center=True, pad_mode="constant")
        self.encoder = LinearSpectralEncoder(fft_size // 2 + 1, feature_width, dropout)
        self.fusion = nn.Sequential(nn.Linear(feature_width, feature_width),
                                    nn.LayerNorm(feature_width), nn.GELU(), nn.Dropout(dropout))

        def residual_path():
            return nn.Sequential(*[ResidualTemporalCNN(feature_width, dropout)
                                   for _ in range(residual_blocks)])

        self.frame_residual = residual_path()
        self.duration_residual = residual_path()
        self.onset_residual = residual_path()
        windows_nightly = sys.platform == "win32" and ".dev" in torch.__version__
        use_cudnn = rnn_backend == "cudnn" or (rnn_backend == "auto" and not windows_nightly)

        def recurrent_path():
            return PortableGRU(feature_width, hidden_size, num_layers=gru_layers,
                               batch_first=True, bidirectional=True, use_cudnn=use_cudnn,
                               dropout=dropout if gru_layers > 1 else 0)

        self.frame_temporal = recurrent_path()
        self.duration_temporal = recurrent_path()
        self.onset_temporal = recurrent_path()
        self.frame_norm = nn.LayerNorm(2 * hidden_size)
        self.duration_norm = nn.LayerNorm(2 * hidden_size)
        self.onset_norm = nn.LayerNorm(2 * hidden_size)
        input_width = feature_width + 2 * hidden_size

        def output_cnn():
            return nn.Sequential(nn.Conv1d(input_width, head_width, 3, padding=1),
                                 nn.GroupNorm(8, head_width), nn.GELU(), nn.Dropout(dropout))

        self.frame_cnn = output_cnn()
        self.onset_cnn = output_cnn()
        self.offset_cnn = output_cnn()
        self.pedal_cnn = output_cnn()
        self.frame_head = nn.Linear(head_width, N_NOTES)
        self.velocity_head = nn.Linear(head_width, N_NOTES)
        self.onset_head = nn.Linear(head_width, N_NOTES)
        self.offset_head = nn.Linear(head_width, N_NOTES)
        self.pedal_head = nn.Linear(head_width, 1)
        self.pedal_onset_head = nn.Linear(head_width, 1)
        self.pedal_offset_head = nn.Linear(head_width, 1)
        self.threshold_module = PitchFiveScoreThresholds()

    def spectrum(self, wave):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self.stft(wave.float()) / (self.config["fft_size"] / 2)

    def forward(self, wave):
        encoded = self.encoder(torch.log1p(10 * self.spectrum(wave))[:, None])
        features = self.fusion(encoded)

        def context(residual, temporal, norm):
            local = residual(features)
            sequence, _ = temporal(local)
            return torch.cat((norm(sequence), local), dim=-1).transpose(1, 2)

        frame_context = context(self.frame_residual, self.frame_temporal, self.frame_norm)
        duration_context = context(self.duration_residual, self.duration_temporal, self.duration_norm)
        onset_context = context(self.onset_residual, self.onset_temporal, self.onset_norm)
        frame_features = self.frame_cnn(frame_context).transpose(1, 2)
        onset_features = self.onset_cnn(onset_context).transpose(1, 2)
        offset_features = self.offset_cnn(duration_context).transpose(1, 2)
        pedal_features = self.pedal_cnn(duration_context).transpose(1, 2)
        return {"frame": self.frame_head(frame_features),
                "velocity": self.velocity_head(frame_features),
                "onset": self.onset_head(onset_features),
                "offset": self.offset_head(offset_features),
                "pedal": self.pedal_head(pedal_features),
                "pedal_onset": self.pedal_onset_head(pedal_features),
                "pedal_offset": self.pedal_offset_head(pedal_features)}


def build_model(config: dict | None = None) -> nn.Module:
    config = dict(config or {"architecture": "frame"})
    architecture = config.pop("architecture", "frame")
    if architecture == "frame":
        return PianoNet()
    if architecture == "onsets":
        return OnsetsPianoNet(**config)
    if architecture == "onsets-calibrated":
        return CalibratedPianoNet(**config)
    if architecture == "onsets-recurrent":
        return RecurrentPianoNet(**config)
    if architecture == "onsets-recurrent-global":
        return GlobalRecurrentPianoNet(**config)
    if architecture == "onsets-multires-global":
        return MultiResolutionPianoNet(**config)
    if architecture == V7_ARCHITECTURE:
        return BalancedPianoNet(**config)
    if architecture == FOURIER_ARCHITECTURE:
        return FourierRecurrentPianoNet(**config)
    if architecture == V9_ARCHITECTURE:
        return ThreeBranchPianoNet(**config)
    if architecture == V10_ARCHITECTURE:
        return HarmonicCQTPianoNet(**config)
    if architecture == V101_ARCHITECTURE:
        return STFTCQTPianoNet(**config)
    if architecture == V11_ARCHITECTURE:
        return STFTFANSustainPianoNet(**config)
    if architecture == V111_ARCHITECTURE:
        return DualSTFTSustainPianoNet(**config)
    if architecture == V12_ARCHITECTURE:
        return SplitFANSustainPianoNet(**config)
    if architecture == V121_ARCHITECTURE:
        return ParallelFANSustainPianoNet(**config)
    if architecture == V122_ARCHITECTURE:
        return SeparateFANSustainPianoNet(**config)
    if architecture == V123_ARCHITECTURE:
        return LargeSeparateFANSustainPianoNet(**config)
    if architecture == V124_ARCHITECTURE:
        return PreGRUFANSustainPianoNet(**config)
    if architecture == V125_ARCHITECTURE:
        return LinearPreGRUFANSustainPianoNet(**config)
    if architecture == V126_ARCHITECTURE:
        return DirectLinearHeadFANSustainPianoNet(**config)
    if architecture == V127_ARCHITECTURE:
        return DirectCNNHeadSustainPianoNet(**config)
    if architecture == V128_ARCHITECTURE:
        return DirectCNNHead10msSustainPianoNet(**config)
    if architecture == V129_ARCHITECTURE:
        return LongSTFTDirectCNNHeadSustainPianoNet(**config)
    if architecture == V1210_ARCHITECTURE:
        return SeparateCNNSustainPianoNet(**config)
    if architecture == V13_ARCHITECTURE:
        return DualGRUSustainPianoNet(**config)
    if architecture == V131_ARCHITECTURE:
        return TripleGRUSustainPianoNet(**config)
    if architecture == V132_ARCHITECTURE:
        return SingleSTFTTripleGRUSustainPianoNet(**config)
    if architecture == V133_ARCHITECTURE:
        return TripleGRUNoBypassSustainPianoNet(**config)
    if architecture == V134_ARCHITECTURE:
        return FourGRUNoBypassSustainPianoNet(**config)
    if architecture == V136_ARCHITECTURE:
        return SingleSTFTPlainCNNFourGRUSustainPianoNet(**config)
    if architecture == V138_ARCHITECTURE:
        return LogMelIndependentCNNFourGRUSustainPianoNet(**config)
    if architecture == V14_ARCHITECTURE:
        return DualLogMelIndependentCNNFourGRUSustainPianoNet(**config)
    if architecture == V141_ARCHITECTURE:
        return SingleLogMelProjectedCNNFourGRUSustainPianoNet(**config)
    if architecture == V142_ARCHITECTURE:
        return CoordinatedDualLogMelFourGRUSustainPianoNet(**config)
    if architecture == V144_ARCHITECTURE:
        return OrthogonalCoordinatedPianoNet(**config)
    if architecture == V145_ARCHITECTURE:
        return IdentityOrthogonalCoordinatedPianoNet(**config)
    if architecture == V15_ARCHITECTURE:
        return DualLogFreq2DCNNCoordinatedPianoNet(**config)
    if architecture == V152_ARCHITECTURE:
        return DualLogFreq2DCNNLinearCoordinatedPianoNet(**config)
    if architecture == V153_ARCHITECTURE:
        return RefinedDualLogFreq2DCNNCoordinatedPianoNet(**config)
    if architecture == V16_ARCHITECTURE:
        return KeyQueryDualLogFreqCoordinatedPianoNet.from_config(**config)
    if architecture == V161_ARCHITECTURE:
        return TransientKeyQueryPianoNet.from_config(**config)
    if architecture == V146_ARCHITECTURE:
        return NormalizedSkipOrthogonalCoordinatedPianoNet(**config)
    if architecture == V143_ARCHITECTURE:
        return NarrowOrthogonalCoordinatedPianoNet(**config)
    if architecture == V137_ARCHITECTURE:
        return SingleSTFTIndependentCNNFourGRUSustainPianoNet(**config)
    if architecture == V135_ARCHITECTURE:
        return SingleSTFTFourGRUSustainPianoNet(**config)
    raise ValueError(f"Unsupported model architecture: {architecture}")
