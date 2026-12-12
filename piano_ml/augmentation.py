"""Versioned training recipes and CPU-only gain diagnostics."""

import math


PROFILE = "v13.8.1"
GAIN_POLICY = "clip_gain_db_v1"
LOGMEL_ARCHITECTURE = "onsets-single-logmel-four-residual-four-gru-sustain"
DUAL_LOGMEL_ARCHITECTURE = "onsets-dual-logmel-four-residual-four-gru-sustain"
COORDINATED_LOGMEL_ARCHITECTURE = "onsets-dual-logmel-coordinated-four-gru-sustain"
ORTHOGONAL_COORDINATED_ARCHITECTURE = "onsets-dual-logmel-orthogonal-coordinated-four-gru-sustain"
IDENTITY_COORDINATED_ARCHITECTURE = "onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain"
NORMALIZED_SKIP_COORDINATED_ARCHITECTURE = "onsets-dual-logmel-normalized-skip-orthogonal-coordinated-four-gru-sustain"
LOGFREQ_ARCHITECTURE = "onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain"
LOGFREQ_LINEAR_ARCHITECTURE = "onsets-dual-logfreq-2d-cnn-coordinated-four-gru-linear-sustain"
LOGFREQ_NORM_VELOCITY_ARCHITECTURE = "onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain"
KEY_QUERY_ARCHITECTURE = "onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain"
TRANSIENT_KEY_QUERY_ARCHITECTURE = "onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain"
NARROW_COORDINATED_ARCHITECTURE = "onsets-dual-logmel-narrow-orthogonal-coordinated-four-gru-sustain"
PROJECTED_SINGLE_LOGMEL_ARCHITECTURE = "onsets-single-logmel-projected-four-residual-four-gru-sustain"
DEFAULT_GAIN_ARCHITECTURES = (DUAL_LOGMEL_ARCHITECTURE, PROJECTED_SINGLE_LOGMEL_ARCHITECTURE,
    COORDINATED_LOGMEL_ARCHITECTURE, NARROW_COORDINATED_ARCHITECTURE, ORTHOGONAL_COORDINATED_ARCHITECTURE,
    IDENTITY_COORDINATED_ARCHITECTURE, NORMALIZED_SKIP_COORDINATED_ARCHITECTURE,
    LOGFREQ_ARCHITECTURE, LOGFREQ_LINEAR_ARCHITECTURE, LOGFREQ_NORM_VELOCITY_ARCHITECTURE,
    KEY_QUERY_ARCHITECTURE, TRANSIENT_KEY_QUERY_ARCHITECTURE)


def gain_range(values):
    if len(values) != 2 or any(not math.isfinite(v) for v in values) or values[0] > values[1]:
        raise ValueError("Gain range must contain two finite, ordered dB values.")
    try:
        ratios = [10. ** (v / 20) for v in values]
    except OverflowError as error:
        raise ValueError("Gain range cannot be represented safely.") from error
    if any(not math.isfinite(v) or v <= 0 or v > 3.4e38 for v in ratios):
        raise ValueError("Gain range cannot be represented safely.")
    return [float(v) for v in values]


def resolve_profile(args, saved, architecture):
    prior = saved.get("training_config", {})
    old_profile = prior.get("training_profile", "legacy")
    default_profile = PROFILE if architecture in DEFAULT_GAIN_ARCHITECTURES and not getattr(args, "resume", None) else old_profile
    profile = getattr(args, "training_profile", None) or default_profile
    requested_range = getattr(args, "gain_db", None)
    if profile not in ("legacy", PROFILE):
        raise ValueError("Unsupported saved training profile.")
    if profile == PROFILE and architecture not in (LOGMEL_ARCHITECTURE, *DEFAULT_GAIN_ARCHITECTURES):
        raise ValueError("The v13.8.1 gain profile requires a compatible V13.8, V14, V15, V16 or V16.1 architecture.")
    if getattr(args, "resume", None) and profile != old_profile:
        raise ValueError("Changing training profile on resume is not supported; start a separate fresh experiment.")
    if profile == "legacy":
        if requested_range is not None:
            raise ValueError("--gain-db requires --training-profile v13.8.1.")
        return {"training_profile": "legacy"}
    if getattr(args, "augment", None) is False or getattr(args, "thresholds_only", False):
        raise ValueError("V13.8.1 requires audio augmentation and recognizer training.")
    previous = prior.get("augmentation_policy")
    if getattr(args, "resume", None) and not isinstance(previous, dict):
        raise ValueError("V13.8.1 checkpoint is missing its augmentation policy.")
    values = gain_range(requested_range if requested_range is not None else
                        previous["gain_db"] if previous else [-12., 6.])
    policy = {"algorithm": GAIN_POLICY, "gain_db": values, "peak_ceiling": .98}
    if previous is not None and previous != policy:
        raise ValueError("Changing augmentation policy on resume is not supported; start a separate fresh experiment.")
    return {"training_profile": PROFILE, "augmentation_policy": policy}


class GainStats:
    def __init__(self):
        self.count = self.limited = 0
        self.values = {key: [math.inf, -math.inf, 0.] for key in ("requested_db", "applied_db")}

    def add(self, metadata):
        if metadata is None:
            return
        requested = metadata["requested_db"].tolist()
        applied = metadata["applied_db"].tolist()
        for a, b in zip(requested, applied):
            self.count += 1
            self.limited += b < a - 1e-6
            for key, value in (("requested_db", a), ("applied_db", b)):
                values = self.values[key]
                values[0] = min(values[0], value)
                values[1] = max(values[1], value)
                values[2] += value

    def result(self):
        if not self.count:
            return None
        return {"clips": self.count, "peak_limited_clips": self.limited,
                "peak_limited_fraction": self.limited / self.count,
                **{key: dict(min=v[0], max=v[1], mean=v[2] / self.count) for key, v in self.values.items()}}
