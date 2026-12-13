# Examples

Run these examples from a source checkout after [installation](getting-started.md#install-from-a-checkout).

## Hand and finger information

Can a decoder perform well on a four-way movement task while predicting
only the hand? The [example script](https://github.com/IPS-Stuttgart/NeuRepTrace/blob/main/examples/representation_evidence.py)
creates four simulated participants with eight trials of each movement per
participant. Each movement pairs the left or right hand with the index
finger or thumb. The decoder receives the two sensor signals alone.

The first command injects hand information in both windows and finger
information from 200 ms onward. The second removes only that finger
signal. Trial labels, noise, splits and randomization seeds are identical.

```bash
python examples/representation_evidence.py --condition-on-hand \
    --permutations 199 --output-dir results/hand-and-finger
python examples/representation_evidence.py --condition-on-hand --hand-only \
    --permutations 199 --output-dir results/hand-only
```

The two options control different parts of the experiment.

- `--hand-only` changes the simulated recordings. The four movement
  labels stay the same. This is the negative control for finger identity.
- `--condition-on-hand` changes the randomization. On each draw it
  reassigns fingers within each participant and hand, leaving hand identity
  fixed. Without this option the randomization can also change the hand.

### Read the reports

Open `report.md` in each output directory and compare `endpoints.csv`.
The early window spans 100–200 ms and the late window 200–300 ms.
Each participant contributes equally. The following values come from
the seeded simulation using 199 refits per condition. The gains are in
bits per forecast relative to a uniform reference.

| Simulated signal | Late total | Late hand | Early finger given hand | Late finger given hand | Adjusted p for late finger |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hand and late finger | 1.784 | 0.890 | −0.044 | 0.894 | 0.005 |
| Hand only | 0.637 | 0.885 | −0.044 | −0.248 | 1.000 |

**The hand-only decoder still beats a uniform forecast overall.** Its hand
gain more than offsets its poor finger predictions. Total gain alone
would miss this distinction. Negative conditional gain means that the
decoder scored worse than the reference at predicting the finger given
the hand. This control tests the analysis on simulated data.

Each run uses one maximum across nine endpoints, formed by three score
components and the two windows plus their paired change. The adjusted
p-values test the within-hand assignment null in each run. The smallest
attainable p-value with 199 draws is 0.005. The results cannot identify
the exact onset of the simulated signal. See
[statistical inference](evidence-statistics.md) for the distinction between
testing exchangeability and testing a change between informative windows.

To check that the runs used the intended design, inspect `hand_only` and
`refit.block_columns` in each `manifest.json`. The latter should contain
`subject` and `hand` for both runs. For a faster smoke test use nine refits
and expect a minimum p-value of 0.1.

## Basic time-resolved decoding

For a smaller example, simulate four recording runs with five face and
five object trials per run. Each fold holds out a complete run. The
first command writes `results/synthetic_decoding.csv` for the second
command to plot.

```bash
python examples/basic/time_resolved_decoding.py
python -m neureptrace.plot_time_decode \
  results/synthetic_decoding.csv \
  --chance 0.5 \
  --out results/synthetic_decoding.png
```

## Public dataset examples

- `examples/nod/README.md` describes the staged NOD natural-image benchmarks.
- `examples/ds000117/README.md` describes a small OpenNeuro `ds000117`
  face-vs-scrambled MEG benchmark for onset-detection sanity checks.
