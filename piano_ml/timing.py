"""Per-model prediction grids without changing legacy module constants."""

from numbers import Integral

SAMPLE_RATE = 16000
LEGACY_HOP_LENGTH = 320
V128_HOP_LENGTH = 160


def validate_hop_length(hop_length=LEGACY_HOP_LENGTH):
    """Validate a sample-count hop; bools and fractional values are errors."""
    if isinstance(hop_length, bool) or not isinstance(hop_length, Integral) or hop_length < 1:
        raise ValueError("Hop length must be a positive integer number of samples.")
    return int(hop_length)


def duration_frames(milliseconds, hop_length=LEGACY_HOP_LENGTH):
    """Convert a positive duration to the nearest number of prediction frames."""
    hop_length = validate_hop_length(hop_length)
    if milliseconds <= 0:
        raise ValueError("Frame duration must be positive.")
    return max(1, round(milliseconds * SAMPLE_RATE / (1000 * hop_length)))


def model_hop_length(model):
    """Resolve one model's grid; models without saved timing retain 20 ms."""
    config = getattr(model, "config", {})
    return validate_hop_length(config.get("hop_length", getattr(model, "hop_length", LEGACY_HOP_LENGTH)))


def validate_checkpoint_timing(saved, model):
    """Reject timing metadata that contradicts the checkpoint's architecture."""
    expected = model_hop_length(model)
    config = saved.get("model_config", {}) or {}
    for metadata in (config, saved, saved.get("training_config", {}) or {}):
        if "sample_rate" in metadata and metadata["sample_rate"] != SAMPLE_RATE:
            raise ValueError(f"Checkpoint sample rate must be {SAMPLE_RATE} Hz.")
        if "hop_length" in metadata and validate_hop_length(metadata["hop_length"]) != expected:
            raise ValueError(
                f"Checkpoint hop length contradicts its model: expected {expected} samples "
                f"({1000 * expected / SAMPLE_RATE:g} ms).")
