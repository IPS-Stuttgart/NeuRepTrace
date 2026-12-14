"""DCT-only recovery for the SciPy function-evaluation limit.

Loaded as sitecustomize ONLY by the recovery workflow's channel-scaled DCT
step and its child workers. Successful fits and all convergence criteria are
unchanged. On the exact observed evaluation-budget stop, repeat from the
original initialization with a larger evaluation budget, not looser tolerance.
"""
from functools import wraps
from types import SimpleNamespace
import numpy as np
from scipy import optimize

MAXFUN = 100_000

def with_budget_retry(original):
    @wraps(original)
    def minimize(fun, x0, *args, **kwargs):
        options = kwargs.get("options") or {}
        eligible = (
            str(kwargs.get("method", "")).lower() == "l-bfgs-b"
            and options.get("maxiter") == 20_000
            and options.get("gtol") == 1e-6
            and options.get("maxfun", 15_000) == 15_000
        )
        initial = np.array(x0, copy=True) if eligible else None
        result = original(fun, x0, *args, **kwargs)
        if (
            eligible and not result.success and result.status == 1
            and "TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT" in str(result.message).upper()
        ):
            retry = dict(kwargs, options=dict(options, maxfun=MAXFUN))
            print("DCT recovery: repeating fresh L-BFGS-B fit with maxfun=100000; maxiter and tolerance unchanged", flush=True)
            return original(fun, initial, *args, **retry)
        return result
    return minimize

optimize.minimize = with_budget_retry(optimize.minimize)

def self_test():
    from sklearn.linear_model import _logistic
    assert _logistic.optimize.minimize is optimize.minimize
    calls = []
    outcomes = [
        SimpleNamespace(success=False, status=1, message="STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT"),
        SimpleNamespace(success=True, status=0, message="CONVERGENCE"),
    ]
    def fake(fun, x0, *args, **kwargs):
        calls.append((np.array(x0, copy=True), kwargs))
        x0[:] = -1
        return outcomes[len(calls)-1]
    opts = {"maxiter": 20_000, "gtol": 1e-6, "ftol": 1e-12, "maxls": 50}
    assert with_budget_retry(fake)(None, np.array([3.0]), method="L-BFGS-B", jac=True, options=opts).success
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][0], calls[1][0])
    assert calls[0][1]["options"] == opts
    assert calls[1][1] == dict(calls[0][1], options=dict(opts, maxfun=MAXFUN))
    assert "maxfun" not in opts
    for result in (outcomes[1], SimpleNamespace(success=False, status=1, message="STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT")):
        once = []
        def no_retry(*args, **kwargs):
            once.append(1)
            return result
        assert with_budget_retry(no_retry)(None, np.array([0.0]), method="L-BFGS-B", options=opts) is result
        assert len(once) == 1
    print("DCT evaluation-limit retry checks passed", flush=True)
