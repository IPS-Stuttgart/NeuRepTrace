# Foundation probes and fine-tuning

The [neural decoder](neural-decoders.md) accepts the
[Braindecode backbones](brain-backbones.md) in four training modes.
Each fit starts with a fresh encoder and classification head. Match the
trial splits, input windows, channel order and optimizer budget across runs.

| `--mode` | Initial encoder | Trainable components |
| --- | --- | --- |
| `linear` | Pretrained, frozen | Linear softmax head |
| `nonlinear` | Pretrained, frozen | Head with 128 hidden units and GELU activation |
| `finetune` | Pretrained | Backbone parameters enabled by the adapter and a linear head |
| `random` | Random initialization | Backbone parameters enabled by the adapter and a linear head |

Start with a linear probe to measure how well a new task can be decoded
from the pretrained embeddings. Compare it with the nonlinear probe using
the same cache. Compare fine-tuning with the random control to assess the
value of initialization. Check that both configurations have matching
architecture parameters. Some backbones keep tokenizers frozen in both
modes, so random initialization can also change the fixed input encoding.

For example, given an EEG dataset config with `neural.backbones.cbramod`
and the required checkpoint settings, run the two probes as follows.

```bash
for mode in linear nonlinear
do
    neureptrace neural-decode eeg.yml --models cbramod --mode "$mode" \
        --protocol loso --cache-dir results/cache \
        --output-dir "results/cbramod-$mode"
done
```

## Fit inside a training fold

The scikit-learn estimator accepts arrays shaped
`(trials, channels, samples)`. Supply the same per-model configuration
as the CLI and keep channels in the specified order.

```python
from neureptrace.decoding.brain_probe import BrainProbe

probe = BrainProbe(
    "cbramod",
    sfreq=200,
    channel_names=channel_names,
    backbone=config["neural"]["backbones"]["cbramod"],
    mode="linear",
    cache_dir="results/cache",
)
probe.fit(X_train, y_train)
features = probe.transform(X_test)
probabilities = probe.predict_proba(X_test)
```

`transform` returns pooled embeddings before standardization. For frozen
probes, a fresh `StandardScaler` learns per-feature statistics exclusively
from the current training rows. Both heads use the same Braindecode
classifier, cross-entropy loss and AdamW optimizer as the other neural
decoders. The estimator returns uncalibrated probabilities in
`probe.classes_` order.

The adapter handles input units. Signal augmentation is available for
`finetune` and `random` during training only. Additive noise acts in the
units of the signal entering the adapter. Choose its scale accordingly.
The model's provenance is available in `probe.provenance_`. Record
possible pretraining overlap with evaluation participants separately
from any adaptation performed inside the experiment.

## Reuse frozen embeddings

Caching is opt-in. Each cache database contains one vector per distinct
float32 input epoch and its integrity checksum. Its identity includes the
backbone configuration, initial weights and persistent buffers, channel
order, sampling rate, input shape, device and Braindecode and PyTorch
versions. Changing the data for one trial triggers extraction for that
trial. Replacing model weights invalidates the old cache even at the same
checkpoint path. The checkpoint is still loaded on each fit to verify its
identity.

The cache stores the embeddings before any training-fold statistics or
label-dependent operations. Linear and nonlinear probes can share it,
including across folds and different trial orders. The two modes with a
trainable backbone reject `cache_dir`. Treat cached embeddings as derived
participant data and use a private local directory.
