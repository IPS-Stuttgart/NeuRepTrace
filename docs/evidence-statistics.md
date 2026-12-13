# Statistical inference for decoder evidence

Use `neureptrace.evidence_statistics.infer_evidence` after scoring held-out
predictions. Supply a finite matrix with one row per participant and one
column per prespecified endpoint. Average repeated measurements within
participants first. Trials, windows, training seeds and cross-validation
folds do not increase the participant count.

Include all tested times, windows, generalization cells and contrasts in
one family. Use comparable units such as bits per trial throughout. The
test compares unstandardized means, so a high-variance endpoint can
dominate the family maximum. Fix the family, direction, scoring rule,
exclusions and permutation count before inspecting results.

## Example with a paired change

Suppose each entry is a participant's held-out score difference between
two conditions, measured in an early and a late window. Test the change
directly by including the within-participant late-minus-early difference.

```python
import numpy as np
from neureptrace.evidence_statistics import infer_evidence

early = np.array([0.01, -0.02, 0.00, 0.03, 0.01, -0.01])
late = np.array([0.03, 0.05, 0.02, 0.07, 0.04, 0.01])
effects = np.column_stack([early, late, late - early])
summary, family = infer_evidence(effects)
summary.index = ["early", "late", "late minus early"]

# Only when the design justifies independently swapping each person's
# paired conditions under the joint null.
tested, family = infer_evidence(
    effects, method="sign_flip", alternative="two-sided", seed=17
)
tested.index = summary.index
assert family["exact"] and family["n_permutations"] == 64
```

In this example, the family-adjusted p-value is 0.03125 for the late
window and 0.0625 for the paired change. At a 5% threshold the late
window passes, while the evidence for a change remains inconclusive.

The default returns equal-participant `mean_effect`, `n_subjects` and
`n_positive` (strictly above zero). Unrequested interval and test columns
remain missing. The number of positive point estimates does not estimate the
prevalence of a true effect. A first crossing of a significance threshold
does not date neural onset.

## Choosing a null

### Paired sign flips

`method="sign_flip"` requires joint invariance under independently
negating each participant's entire endpoint vector, with at least two
participants. Independent centrally symmetric vectors are one sufficient
model. A zero mean by itself is insufficient. In particular, held-out
log-score gains against a baseline may be asymmetric even in the absence
of a signal. Shared training data across leave-one-subject-out folds
can also invalidate participant flips.

Each draw uses one sign per person across the whole family. If the
`n_permutations` budget covers all 2ⁿ assignments, the test enumerates
them including the identity. Otherwise it samples uniformly with
replacement using `seed`. The reference center is zero.

### Full permutation refits

`method="refit"` accepts an iterable of exactly `n_permutations` null
matrices through `null_effects`. Each matrix must have the same participant
and endpoint order as the observation. If both inputs are pandas DataFrames,
the row and column labels must match. NeuRepTrace checks shapes and numerical
validity. The experiment determines which randomizations are valid.

Generate one joint randomization per draw, keeping each trial intact across
time and respecting the exchangeability blocks of the design. For example,
`neureptrace.evidence_refits.permutation_refits` streams whole-trial label
randomizations within participants and optional blocks. Score each returned
observation table using the identical analysis. Repeat every label-dependent
step, including selection, tuning, calibration and training. Merely relabeling
predictions from a decoder fitted to the original labels can invalidate the
test. Record the generator seed separately from `infer_evidence`'s seed.

The null concerns exchangeability of the assigned labels under those
restrictions. With one participant it supports only a conditional test on
that participant's data. Even across participants, a label randomization
can reject a global no-association null while the observed mean score gain
is negative. Assess predictive utility using the observed effect and
baseline. For a specific temporal change, the randomization must also
be valid for the proposed comparison when both windows carry signal.

## Reading the tests

For each endpoint, subtract `reference_center` from its equal-participant
mean. A refitted decoder can have different expected scores across time
even under randomized labels. The refit center therefore averages the
observed mean and all randomized means for that endpoint, treating each
assignment symmetrically. `mean_effect` stays in the original units.

Orient the centered statistic with `greater` (unchanged), `less` (negated)
or `two-sided` (absolute value). Use the same transformation for each draw.

- `p_raw` compares the endpoint with its own null distribution.
- `p_fwer` compares it with the maximum across the entire family in each draw.
- `p_omnibus` compares the largest observed statistic with those same maxima.
  It equals the smallest `p_fwer`.

Under the complete joint null and a valid design, the maximum test controls
the probability of any false rejection in the family. Strong family-wise
error control under partial alternatives needs additional justification,
such as subset pivotality, where the joint null distribution for the true
null endpoints is unaffected by signals elsewhere. Repeated analyses with
different families are outside this correction.

Count ties as exceedances, allowing for floating-point roundoff. Exact
tests divide the count by the number of assignments. Monte Carlo tests,
including refits, use `(count + 1) / (n_permutations + 1)`. The report gives
the actual draw count and a lower bound `p_floor` on attainable p-values.
For exact flips the bound is 1/2ⁿ for one-sided tests and 2/2ⁿ for
two-sided tests. For Monte Carlo tests it is 1/(B + 1) with B random draws.
Ties can raise the attainable minimum.

## Optional participant intervals

Request `n_bootstrap` (for example, 5000) only when it is reasonable to
resample participants as independent, identically distributed units.
Overlapping training sets in leave-one-subject-out decoding can violate
this assumption. Leave the default of zero when dependence is unresolved.
This option uses a separate random stream and can be used without tests.

Each bootstrap sample resamples participant rows with replacement, preserving
the entire trajectory. `ci_low` and `ci_high` are pointwise percentile
intervals at nominal coverage `1 - alpha`. The simultaneous band
(`simultaneous_low`, `simultaneous_high`) adds and subtracts the same radius
from every observed mean. Its radius is the empirical `1 - alpha` quantile
of the maximum absolute bootstrap mean error across endpoints. Both are
approximate and can under-cover with few participants. They characterize
variation across participant scores conditional on the fitted workflow.
They neither refit decoders nor invert the randomization tests.

## Further reading

- [Winkler et al. on exchangeability and permutation inference](https://pubmed.ncbi.nlm.nih.gov/24530839/)
- [Phipson and Smyth on Monte Carlo permutation probabilities](https://pubmed.ncbi.nlm.nih.gov/21044043/)
- [Allefeld et al. on prevalence and population claims in decoding](https://pubmed.ncbi.nlm.nih.gov/27450073/)
