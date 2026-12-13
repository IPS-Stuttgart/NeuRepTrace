"""Fit ordinary or domain-weighted pooled L2 logistic regression with a fixed loss scale."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


class PooledReadout:
    """Keep the source design on the selected device across target calibration draws."""

    def __init__(self, source, labels, classes, *, device="cpu"):
        if device == "cuda":
            import cupy as xp
        elif device == "cpu":
            xp = np
        else:
            raise ValueError(f"Unknown pooling device {device}")
        self.xp = xp
        original = xp.asarray(source, dtype=xp.float64, order="C")
        self.classes = np.asarray(classes)
        self.source_y, self.source_weight = self._encode(labels, len(source))
        # An invertible change of optimizer coordinates improves conditioning.
        # Every feature direction is retained; the penalty is still isotropic
        # in the original coordinates and fitted probabilities are unchanged.
        self.center = self.source_weight @ original
        centered = original - self.center
        covariance = centered.T @ (self.source_weight[:, None] * centered)
        spectrum, self.axes = xp.linalg.eigh(covariance)
        self.spectrum = xp.maximum(spectrum, 0)
        self.source = centered @ self.axes
        self.source_fast = self.source.astype(xp.float32) if device == "cuda" else None

    def _encode(self, labels, n):
        labels = np.asarray(labels)
        classes, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
        if labels.shape != (n,) or not np.array_equal(classes, self.classes):
            raise ValueError("Pooled domains require the same sorted classes and one label per trial.")
        return self.xp.asarray(y), self.xp.asarray(1.0 / (len(classes) * counts[y]))

    def _domain(self, x, y, weights, coefficients, intercept):
        xp = self.xp
        logits = x @ coefficients.astype(x.dtype, copy=False) + intercept
        logits -= xp.max(logits, axis=1, keepdims=True)
        exp = xp.exp(logits)
        normalizer = exp.sum(axis=1, keepdims=True)
        index = xp.arange(len(x))
        loss = weights @ (xp.log(normalizer[:, 0]) - logits[index, y])
        errors = exp / normalizer
        errors[index, y] -= 1
        errors *= weights[:, None]
        return loss, x.T @ errors.astype(x.dtype, copy=False), errors.sum(axis=0)

    def fit(self, target, target_labels, target_share, initial=None):
        """Minimize weighted mean cross-entropy + ||W||²/256 (128 effective rows, C=1)."""
        if not 0 < target_share < 1:
            raise ValueError("Both pooled domains require a positive weight.")
        xp = self.xp
        x = xp.asarray(target, dtype=xp.float64, order="C")
        if x.ndim != 2 or x.shape[1] != self.source.shape[1]:
            raise ValueError("Source and target must share the same feature axes.")
        yt, wt = self._encode(target_labels, len(x))
        shape = (x.shape[1] + 1, len(self.classes))
        source_weights = self.source_weight * (1 - target_share)
        target_weights = wt * target_share
        to_host = np.asarray if xp is np else xp.asnumpy
        x = (x - self.center) @ self.axes
        m = len(self.classes)
        # Source covariance is diagonal in this basis. Add the target curvature
        # as a low-rank square-root correction in its training-row span.
        source_scale = 1 / xp.sqrt(1 / 128 + (1 - target_share) * self.spectrum / m)
        # Damp the initial uniform-response target curvature in the preconditioner.
        target_scaled = xp.sqrt(0.08 * target_weights[:, None] / m) * (x * source_scale)
        eigenvalues, u = xp.linalg.eigh(target_scaled @ target_scaled.T)
        selected = eigenvalues > max(float(eigenvalues[-1]) * 1e-12, 1e-15)
        eigenvalues = eigenvalues[selected]
        v = target_scaled.T @ (u[:, selected] / xp.sqrt(eigenvalues))
        target_factors = xp.sqrt(1 + eigenvalues)
        bias_scale = np.sqrt(m)

        def target_transform(w, factors):
            return w + v @ ((factors[:, None] - 1) * (v.T @ w))

        source_design = self.source

        def loss_and_gradient(vector):
            params = xp.asarray(vector).reshape(shape)
            w = source_scale[:, None] * target_transform(params[:-1], 1 / target_factors)
            bias = bias_scale * params[-1]
            sl, sg, sb = self._domain(source_design, self.source_y, source_weights, w, bias)
            tl, tg, tb = self._domain(x, yt, target_weights, w, bias)
            loss = sl + tl + xp.sum(w * w) / 256.0
            grad = xp.vstack(
                (
                    target_transform(source_scale[:, None] * (sg + tg + w / 128), 1 / target_factors),
                    bias_scale * (sb + tb),
                )
            )
            return float(loss), to_host(grad).ravel()

        start = np.zeros(shape)
        if initial is not None:
            w0 = xp.asarray(initial[:-1])
            rotated = (self.axes.T @ w0) / source_scale[:, None]
            start[:-1] = to_host(target_transform(rotated, target_factors))
            start[-1] = to_host((xp.asarray(initial[-1]) + self.center @ w0) / bias_scale)
        fast_iterations = 0
        if self.source_fast is not None:
            # Only the warm start uses FP32 source matrix products. Final
            # optimality checks and objective values always use FP64.
            source_design = self.source_fast
            warm = minimize(
                loss_and_gradient,
                start.ravel(),
                jac=True,
                method="L-BFGS-B",
                options={"gtol": 1e-6, "ftol": 1e-10, "maxiter": 300, "maxcor": 10},
            )
            fast_iterations = int(warm.nit)
            start = warm.x
            source_design = self.source
        result = minimize(
            loss_and_gradient,
            start.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-8, "ftol": 1e-13, "maxiter": 1000, "maxcor": 12},
        )
        # Report convergence in the original objective, independently of the
        # scales chosen above. The intercept accounts for source centering.
        transformed_g = xp.asarray(result.jac).reshape(shape)
        gb = transformed_g[-1] / bias_scale
        gw = self.axes @ (target_transform(transformed_g[:-1], target_factors) / source_scale[:, None])
        residual = max(
            float(xp.max(xp.abs(gw + self.center[:, None] * gb))),
            float(xp.max(xp.abs(gb))),
        )
        if not result.success or residual > 2e-6:
            raise RuntimeError(f"Pooled fit failed: {result.message}, maximum gradient {residual}")
        params = xp.asarray(result.x).reshape(shape)
        raw_w = self.axes @ (source_scale[:, None] * target_transform(params[:-1], 1 / target_factors))
        raw_b = bias_scale * params[-1] - self.center @ raw_w
        return to_host(xp.vstack((raw_w, raw_b))), {
            "iterations": int(result.nit),
            "warm_start_iterations": fast_iterations,
            "max_gradient": residual,
            "objective": float(result.fun),
        }

    @staticmethod
    def predict(coefficients, evaluation):
        return softmax(
            np.asarray(evaluation, dtype=np.float64) @ coefficients[:-1] + coefficients[-1],
            axis=1,
        )
