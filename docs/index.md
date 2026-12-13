# NeuRepTrace

Does a decoder recognize a particular movement, or just the hand involved?
NeuRepTrace compares held-out M/EEG predictions with a specified reference
and tracks the difference over time. It combines classical decoders and
optional [Braindecode models](neural-decoders.md) with explicit training,
calibration and evaluation splits.

**[Start with a four-class simulation](getting-started.md)** or
[run the example in Python](api-overview.md). Both work with the standard
installation and require no external dataset.

## Choose a research question

| Question | Analysis |
| --- | --- |
| What can the decoder distinguish? | [Score gain over task priors and separate coarse from fine distinctions](evidence.md) |
| When does predictive information change? | [Compare prespecified windows within each participant](evidence-statistics.md#example-with-a-paired-change) |
| Does the result generalize? | [Hold out runs or participants and control the target calibration budget](neural-decoders.md#compare-across-and-within-subjects) |
| How strong is the evidence? | [Audit the design](validation-checklist.md), [choose a null](evidence-statistics.md#choosing-a-null) and [refit under blocked permutations](evidence-refits.md) |

## Interpret the result

The [hand-only control](examples.md#hand-and-finger-information) illustrates
how a decoder can predict broad categories while missing the finer
distinction of interest. On real recordings, consider task cues, movement
artifacts and shared stimuli as alternative explanations for predictive
gain. Fitted states, threshold crossings and candidate replay sequences
remain exploratory until separately validated.

For public NOD and THINGS datasets, see [benchmarking](benchmarking.md)
and [data staging](data-staging.md).
