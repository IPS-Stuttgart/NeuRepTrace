"""Run the packaged demo from a source checkout.

python examples/representation_evidence.py --condition-on-hand --permutations 9

The same options work with `neureptrace demo` after installing the wheel.
"""

from neureptrace.demo import CONTRASTS, HANDS, WINDOWS, fit_predict, main, simulate

__all__ = ["CONTRASTS", "HANDS", "WINDOWS", "fit_predict", "main", "simulate"]


if __name__ == "__main__":
    main()
