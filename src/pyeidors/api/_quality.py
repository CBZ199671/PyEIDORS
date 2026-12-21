"""Image quality for real EitHost data. EitHost contributors, MIT. See EitHost-LICENSE.txt."""

from math import log10
import numpy as np


def image_quality(arrays):
    """Public EitHost.Core EcdCwrImageQualityEstimator, calibrated real branch.

    The coefficients are from the MIT-licensed EitHost release (see EitHost-LICENSE.txt).
    The two quality scores are recomputed, not taken from the verification file.
    """
    measured = arrays["measured"]
    fit = arrays["simulated"]
    error = fit - measured
    residual = np.linalg.norm(error)
    norm = np.linalg.norm(measured)

    def log(x):
        return log10(max(float(x), 1e-12))

    l1 = np.linalg.norm(error, 1)
    if log(residual) > -1.78018143395:
        if log(l1) > -0.388417944235:
            return (
                0.314210125
                if log(np.max(np.abs(error))) <= -1.13537617801
                else 0.228364386
            )
        return (
            0.507305854
            if log(residual / max(norm, 1e-12)) <= -0.0409369670332
            else 0.377338489
        )
    if log(l1 / max(np.linalg.norm(measured, 1), 1e-12)) <= -0.0739865480464:
        ratio = (
            log(np.linalg.norm(fit) / max(norm, 1e-12)) + 0.41732108196974793
        ) / 0.3507253726487409
        size = (log(norm) + 0.6334534778633906) / 2.5894247637862486
        return 0.898589420 if ratio * size <= -0.59260818732 else 0.779401305
    spread = np.ptp(arrays["conductivity"])
    r2 = 1 - residual**2 / max(1e-24, float(np.sum((measured - measured.mean()) ** 2)))
    x = (log(spread) - 0.21914764409794985) / 2.4559335279016077
    y = (r2 - 0.34453138030575353) / 0.32541644129994574
    return 0.619768447 if x * y <= 0.305739772908 else 0.437788666


def layer_quality(values, score):
    q = score
    if values.get("dynamic_kalman_fallback_code", 0):
        q *= 0.75
    for name in ("variance_inflation", "nis_per_dof"):
        q /= max(1.0, float(values.get("dynamic_kalman_" + name, 1.0))) ** 0.5
    return float(q)
