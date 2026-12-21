"""Causal diagonal Kalman filter. No extra lookahead beyond EitHost's two blocks."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .request import positive


@dataclass(frozen=True)
class State:
    identity: tuple
    block: int
    count: int
    delta: np.ndarray
    variance: np.ndarray
    scale: float
    safe: bool = False


def _rms(x):
    return float(np.sqrt(np.mean(np.abs(x) ** 2)))


def _unstable(delta, raw, config):
    a = raw.real - np.median(raw.real)
    b = delta.real - np.median(delta.real)
    scale = max(1e-6, np.median(np.abs(1 + raw.real)))
    if _rms(b - a) <= config("static_guard_minimum_deviation_relative", 0.01) * scale:
        return False
    rms = _rms(b) / max(_rms(a), 0.005 * scale)
    robust = np.quantile(np.abs(b), 0.995) / max(
        np.quantile(np.abs(a), 0.995), 0.01 * scale
    )
    return rms > config("static_guard_rms_ratio", 1.75) or robust > config(
        "static_guard_robust_ratio", 2
    )


def update(sessions, frame, raw, jac, *, paper=False):
    """All state changes are replacements, allowing atomic sequence rollback."""
    start = perf_counter()
    md = frame.metadata

    def get(name, default=None):
        return md.get("dynamic_kalman_" + name, default)

    def config(name, default):
        return positive(get(name, default), "dynamic_kalman_" + name)

    session, fingerprint = get("session_id"), get("fingerprint")
    if not all(isinstance(x, str) and x.strip() for x in (session, fingerprint)):
        raise ValueError("Dynamic reconstruction needs session_id and fingerprint")
    mode = get("mode", "auto")
    gate = get("innovation_gate", "inflate")
    if mode not in ("auto", "fast_image", "measurement") or gate not in (
        "none",
        "reject",
        "inflate",
    ):
        raise ValueError("Invalid dynamic mode or innovation gate")
    if get("upstream_latency_frames", 2) != 2:
        raise ValueError("EitHost centered latency must be two blocks")
    decay = config("transition_decay_per_block", 1.0)
    max_inflate = config("max_variance_inflation", 100.0)
    threshold = config("nis_threshold_per_dof", 9.0)
    q = config("process_noise_relative_std", 0.15 if mode == "measurement" else 0.05)
    r = config("measurement_noise_relative_std", 0.10)
    initial = config("initial_relative_std", 0.5)
    anchor = config("static_noser_anchor_relative_std", 0.10)
    minimum = get("static_noser_anchor_minimum_gain", 0.75)
    if decay > 1 or max_inflate < 1 or not 0 <= minimum <= 1:
        raise ValueError("Invalid Kalman transition, inflation or anchor gain")

    key = (md.get("set_label"), session)
    identity = (
        fingerprint,
        frame.route,
        frame.size,
        frame.mode,
        frame.dtype,
        frame.orientation,
        frame.alpha,
        mode,
        md.get("frequency_hz"),
    )
    prev = sessions.get(key)
    if get("reset", False) or prev is None or prev.identity != identity:
        prev = None
    if prev and frame.block <= prev.block:
        raise ValueError("Dynamic blocks must increase within each session")
    components = 2 if np.iscomplexobj(raw) else 1
    product = jac.size * components**2
    limit = config("max_measurement_state_product", 2_000_000 * components**2)
    fallback = mode == "measurement" and (product > limit or bool(prev and prev.safe))
    measurement = mode == "measurement" and not fallback
    # The paper filters absolute conductivities. Store the state relative
    # to the background as before, but evaluate process and sensor variances
    # in the absolute domain. This also preserves a non-unit decay setting.
    absolute = paper and not measurement
    if absolute:
        measured_level = np.abs(1 + raw)
        local_scale = np.maximum(
            measured_level, max(1e-6, 0.05 * float(np.median(measured_level)))
        )
        confidence = float(np.clip(np.mean(frame.weights), 0.02, 1.0))
    # Keep the reference amplitude causal. An isolated target spike must not
    # choose the noise variance against which it will itself be evaluated.
    scale = max(_rms(raw), 1e-9) if prev is None else prev.scale
    action, count, nis, gain, inflation = 0, 1, 0.0, 1.0, 1.0
    x = raw
    var = np.full(len(raw), (initial * scale) ** 2)
    if absolute:
        var = (initial * local_scale) ** 2
    if prev is not None:
        gap = frame.block - prev.block
        transition = decay**gap
        prior = transition * prev.delta
        steps = gap if decay == 1 else (1 - transition**2) / (1 - decay**2)
        p = transition**2 * prev.variance + steps * (q * scale) ** 2
        if absolute:
            prior = transition * (1 + prev.delta) - 1
            local_scale = np.maximum(local_scale, np.abs(1 + prior))
            p = transition**2 * prev.variance + gap * (q * local_scale) ** 2
        if measurement:
            # Whiten by sqrt(W) instead of dividing by possibly zero weights.
            use = frame.weights > 0
            w = np.sqrt(frame.weights[use])
            h = w[:, None] * jac[use]
            obs = w * frame.measured[use]
            innovation = obs - h @ prior
            noise = (r * max(_rms(h @ prev.delta), 1e-10)) ** 2
            hp = h * p
            base = hp @ h.T

            def factor(multiplier):
                s = base.copy()
                s.flat[:: len(s) + 1] += noise * multiplier
                return cho_factor(s, check_finite=False)

            chol = factor(1)
            weighted = cho_solve(chol, innovation, check_finite=False)
            nis = float(np.vdot(innovation, weighted).real / (len(obs) * components))
        else:
            innovation = raw - prior
            noise = (
                (r * local_scale) ** 2 / confidence if absolute else (r * scale) ** 2
            )
            nis = float(np.mean(np.abs(innovation) ** 2 / (p + noise)) / components)

        action = 1
        if get("innovation_candidate", False) and nis > threshold:
            if gate == "reject":
                action = 2
            elif gate == "inflate":
                action, inflation = 3, min(max_inflate, nis / threshold)

        if action == 2:
            x, var, gain = prior, p, 0.0
        elif measurement:
            if inflation != 1:
                chol = factor(inflation)
            k = cho_solve(chol, hp, check_finite=False).T
            predicted = prior + k @ innovation
            post = np.maximum(p - np.einsum("ij,ji->i", k, hp), 0)
            # Anchor the voltage-space update in the same frame's regularized image.
            blend = np.maximum(
                minimum, post / (post + (anchor * scale) ** 2 * inflation)
            )
            x = predicted + blend * (raw - predicted)
            var = (1 - blend) * post
            gain = float(np.mean(blend))
            if _unstable(x, raw, config):
                action, fallback, x, gain = 4, True, raw, 1.0
                var.fill((initial * scale) ** 2)
        else:
            k = p / (p + noise * inflation)
            x, var, gain = prior + k * innovation, (1 - k) * p, float(k.mean())
            if absolute:
                var = (1 - k) ** 2 * p + k**2 * noise * inflation
        count = prev.count + 1
        if action not in (2, 3):
            scale = max(1e-9, 0.9 * scale + 0.1 * _rms(raw))

    if absolute:
        var = np.clip(var, 1e-16, 1e12)
    x = x.astype(raw.dtype, copy=False)
    if not np.isfinite(x).all() or not np.isfinite(var).all() or not np.isfinite(nis):
        raise ValueError("Non-finite dynamic state")
    sessions.pop(key, None)
    if len(sessions) >= 32:
        del sessions[next(iter(sessions))]
    sessions[key] = State(identity, frame.block, count, x, var, scale, fallback)
    diagnostics = dict(
        action_code=action,
        nis_per_dof=nis,
        gain_mean=gain,
        variance_inflation=inflation,
        update_count=count,
        total_latency_frames=2,
        mode_code=int(measurement),
        fallback_code=int(fallback),
        solve_seconds=perf_counter() - start,
    )
    return x, {"dynamic_kalman_" + k: v for k, v in diagnostics.items()}
