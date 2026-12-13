# Neural decoders

The [epoch decoder guide](../neural-decoders.md) covers installation,
model names, protocols and dataset configs. The standard installation
supports `models=["logistic"]`. The default networks and pretrained
encoders require the `braindecode` extra.

## Epoch evaluation

Pass one metadata row per trial. `group_column` identifies the participant
and `run_column` can keep runs together in within-subject or paired
protocols. Epoch times are in seconds. `window_ms` and `step_ms` are in
milliseconds. By default the decoder uses the entire selected interval.

The second return value is a `ProbabilityObservationTable`. Its `frame`
attribute is the input to [evidence analysis](evidence.md). The
[observation schema](observation-schema.md) describes export fields.

::: neureptrace.neural_decode.evaluate_neural_decoders
    options:
      heading_level: 3

::: neureptrace.io.dataset.EpochDataset
    options:
      heading_level: 3
      members: [infer_sampling_frequency]

::: neureptrace.observations.ProbabilityObservationTable
    options:
      heading_level: 3
      members: [from_decoded_fold, concat, validate, to_csv]

## Trial partitions

Use `neural_splits` to inspect the training, adaptation, calibration
and test indices before fitting. Indices refer to the arrays passed
to the generator. Keep the mapping to the original trial IDs when
filtering the dataset.

::: neureptrace.neural_protocols.neural_splits
    options:
      heading_level: 3

## Estimators

For custom loops, import `BrainDecoder` and `BrainProbe` from
`neureptrace.decoding`. Fit a fresh estimator on each training partition.
Use `classes_` for the column order of `predict_proba`. A probe can use
[frozen embeddings or a trainable encoder](../brain-probe.md).

::: neureptrace.decoding.brain_decoder.BrainDecoder
    options:
      heading_level: 3
      members: [fit, predict, predict_proba, transform]
      merge_init_into_class: true

::: neureptrace.decoding.brain_probe.BrainProbe
    options:
      heading_level: 3
      members: [fit, predict, predict_proba, transform]
      merge_init_into_class: true

## Signal transformations

`evaluate_neural_decoders` accepts the
[preprocessing and augmentation mappings](../signal-pipeline.md)
directly. Use these functions when assembling your own pipeline.
Apply stochastic augmentation only to training batches.

::: neureptrace.signal_pipeline.preprocess_epochs
    options:
      heading_level: 3

::: neureptrace.signal_pipeline.build_augmentations
    options:
      heading_level: 3

::: neureptrace.signal_pipeline.augmentation_kwargs
    options:
      heading_level: 3

## Pretrained encoders

Check the [input requirements](../brain-backbones.md) for modality,
physical units, sampling frequency and channel layout before building
the model. Preserve the returned provenance with your experiment.

::: neureptrace.decoding.brain_backbones.validate_backbone
    options:
      heading_level: 3

::: neureptrace.decoding.brain_backbones.build_backbone
    options:
      heading_level: 3
