"""Stateless, versioned streams for controlled window-sampling experiments."""

import hashlib
import json
import random


SAMPLING_POLICY_VERSION = "recording_window_streams_v1"
WINDOW_SAMPLING_POLICIES = ("uniform", "stratified-jitter")


def stream_seed(seed, epoch, recording, slot, stream):
    """Stable across processes, access order and Python hash randomization."""
    value = [SAMPLING_POLICY_VERSION, seed, epoch, str(recording).replace("\\", "/"), slot, stream]
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def window_start(policy, latest_start, windows_per_file, slot, *, seed, epoch, recording):
    rng = random.Random(stream_seed(seed, epoch, recording, slot, "window"))
    fraction = rng.random()
    if policy == "stratified-jitter":
        fraction = (slot + fraction) / windows_per_file
    elif policy != "uniform":
        raise ValueError("Unsupported window sampling policy.")
    return latest_start * fraction


def resolve_sampling_policy(requested, prior=None, *, resume=False, seed=0):
    """Missing old metadata means legacy sampling, never a silent migration."""
    prior = prior or {}
    previous = prior.get("window_sampling")
    if requested is not None and requested not in WINDOW_SAMPLING_POLICIES:
        raise ValueError("Window sampling must be uniform or stratified-jitter.")
    if previous is not None and previous not in WINDOW_SAMPLING_POLICIES:
        raise ValueError("Unsupported saved window sampling policy.")
    if resume and requested is not None and requested != previous:
        raise ValueError("Changing window sampling on resume is not supported; start a separate fresh experiment.")
    policy = previous if resume else requested
    if policy is None:
        return {}
    if resume and prior.get("sampling_policy_version") != SAMPLING_POLICY_VERSION:
        raise ValueError("Unsupported or missing saved sampling policy version.")
    sampling_seed = prior.get("sampling_seed", prior.get("seed", seed)) if resume else seed
    if isinstance(sampling_seed, bool) or not isinstance(sampling_seed, int) or not 0 <= sampling_seed < 2 ** 32:
        raise ValueError("Sampling seed must be an integer between 0 and 4294967295.")
    if resume and seed != sampling_seed:
        raise ValueError("Changing the controlled sampling seed on resume is not supported.")
    return {"window_sampling": policy, "sampling_policy_version": SAMPLING_POLICY_VERSION,
            "sampling_seed": sampling_seed}
