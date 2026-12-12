"""Optional inference-time note-release settings, independent of model weights."""

import math
from numbers import Real


def normalize_release_settings(value=None):
    """Validate saved overrides; missing settings retain the original decoder."""
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - {"release_threshold", "release_ms"}:
        raise ValueError("Unsupported note-release settings.")
    result = {}
    for name, number in value.items():
        if number is None:
            continue
        if isinstance(number, bool) or not isinstance(number, Real) or not math.isfinite(number):
            raise ValueError(f"{name} must be a finite number.")
        if name == "release_threshold" and not .05 < number < .95:
            raise ValueError("Release threshold must be strictly between 0.05 and 0.95.")
        if name == "release_ms" and number <= 0:
            raise ValueError("Release persistence must be positive milliseconds.")
        result[name] = float(number)
    return result
