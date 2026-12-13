# NeuRepTrace

NeuRepTrace compares held-out M/EEG decoder probabilities with explicit
references to study which labels are predictable and how that changes
over time.

- [Decode M/EEG epochs](neural-decoders.md) with logistic regression,
  Braindecode models or pretrained encoders.
- [Measure predictive evidence](evidence.md) over a fixed prior or matched
  forecasts. Compare coarse and fine distinctions across planned windows.
- [Choose an inference procedure](evidence-statistics.md) and check when
  [blocked permutations and refitting](evidence-refits.md) are justified.

The project supports public decoding benchmarks such as NOD-MEG/NOD-EEG
and THINGS-EEG/MEG, as well as exploratory temporal-state and replay analyses.
