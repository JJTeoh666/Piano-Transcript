"""Versioned event target, loss and decoder semantics outside tensor dimensions."""

from .event_targets import (DEFAULT_EVENT_TARGET_HALF_WIDTH, LEGACY_EVENT_TARGET_MODE,
                            TRIANGULAR_EVENT_TARGET_MODE, validate_event_target_policy)
from .model import (V123_ARCHITECTURE, V124_ARCHITECTURE, V125_ARCHITECTURE, V126_ARCHITECTURE,
                    V127_ARCHITECTURE, V128_ARCHITECTURE, V129_ARCHITECTURE, V13_ARCHITECTURE,
                    V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE,
                    V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE,
                    V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE,
                    V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, V15_ARCHITECTURES,
                    V153_ARCHITECTURE, V1210_ARCHITECTURE, REFINED_ARCHITECTURES,
                    V161_ARCHITECTURE)


V161_EVENT_TARGET_HALF_WIDTH = 0.05


def default_event_policy(architecture=None):
    triangular = architecture in (V123_ARCHITECTURE, V124_ARCHITECTURE, V125_ARCHITECTURE, V126_ARCHITECTURE, V127_ARCHITECTURE, V128_ARCHITECTURE, V129_ARCHITECTURE, V13_ARCHITECTURE, V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES, V1210_ARCHITECTURE)
    policy = {"event_target_mode": TRIANGULAR_EVENT_TARGET_MODE if triangular else LEGACY_EVENT_TARGET_MODE,
              "event_target_half_width": DEFAULT_EVENT_TARGET_HALF_WIDTH,
              "event_loss_weighting": "target_weighted_bce" if triangular else "positive_class",
              "decoder_profile": "triangular_peaks_v1" if triangular else "legacy"}
    if architecture in REFINED_ARCHITECTURES:
        policy["pedal_event_target_mode"] = TRIANGULAR_EVENT_TARGET_MODE
    if architecture == V161_ARCHITECTURE:
        # V16.1: ±50 ms triangles, i.e. 11 frames on its 10 ms grid.
        policy["event_target_half_width"] = V161_EVENT_TARGET_HALF_WIDTH
    return policy


def normalize_event_policy(value=None):
    """Missing checkpoint metadata deliberately preserves legacy behavior."""
    policy = default_event_policy()
    allowed = set(policy) | {"pedal_event_target_mode"}
    if value is not None:
        if not isinstance(value, dict) or set(value) - allowed:
            raise ValueError("Unsupported checkpoint event policy.")
        policy.update(value)
    validate_event_target_policy(policy["event_target_mode"], policy["event_target_half_width"])
    if "pedal_event_target_mode" in policy:
        validate_event_target_policy(policy["pedal_event_target_mode"], policy["event_target_half_width"])
    expected = ("target_weighted_bce" if policy["event_target_mode"] == TRIANGULAR_EVENT_TARGET_MODE
                else "positive_class")
    if policy["event_loss_weighting"] != expected:
        raise ValueError("Event loss weighting does not match the saved target policy.")
    if policy["decoder_profile"] not in ("legacy", "triangular_peaks_v1"):
        raise ValueError("Unsupported event decoder profile.")
    return policy


def model_event_policy(model):
    return normalize_event_policy(getattr(model, "event_policy", None))


def target_policy_options(policy):
    options = {key: policy[key] for key in ("event_target_mode", "event_target_half_width")}
    if "pedal_event_target_mode" in policy:
        options["pedal_event_target_mode"] = policy["pedal_event_target_mode"]
    return options
