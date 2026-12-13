# Braindecode foundation encoders

Install `python -m pip install -e '.[braindecode]'` and choose a
[probe or fine-tuning mode](brain-probe.md). Each adapter consumes epochs
in the dataset's channel order and returns Braindecode's pooled
`return_features=True` embedding. NeuRepTrace discards the original task
head. Existing external TorchScript and precomputed-feature workflows
remain independent of these adapters.

## Choose a compatible checkpoint

| Model and pinned weights | Modality | Required rate | Minimum samples per window |
| --- | --- | ---: | ---: |
| [brainomni](https://huggingface.co/braindecode/brainomni-tiny-pretrained/tree/9b1b65ca01d39fd820ab55dd77ea213c32a4bc69) | EEG or sensor MEG | 256 Hz | 512 |
| [megxl](https://huggingface.co/braindecode/megxl-pretrained/tree/0446ce5d77d0d0297e59e3a536b2e44f30815eb5) | Sensor MEG | 50 Hz | 12 |
| [meggpt](https://huggingface.co/braindecode/meggpt-pretrained/tree/ef0e61b990fafcc764f4028a19cf6cb0c7c6ad94) | Source MEG | 250 Hz | 100 |
| [cbramod](https://huggingface.co/braindecode/cbramod-pretrained/tree/f97752d786867c45e8da6a18c22d2ed542592b6e) | EEG | 200 Hz | 200 |
| [eegpt](https://huggingface.co/braindecode/eegpt-pretrained/tree/219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e) | EEG | 256 Hz | 64 |

These conservative minima require one complete tokenizer window, hop,
patch or segment. A 350 ms trial cannot support a 2 s BrainOmni window.
Select longer epochs or another model. The minimum gives no assurance of
useful temporal resolution. The adapters retain the model's boundary
handling, including right padding. EEGPT requires multiples of 32 samples
to avoid dropping the tail. Supply distinct standard electrode names from
`braindecode.models.eegpt.EEGPT_CHANNELS`. The adapter disables the random
19-channel projection. It records any of AF7, AF8, PO5 and PO6, whose
embeddings did not receive pretraining according to the model card.

## EEG example

Add this block to an EEG dataset config whose input uses volts. Use at least
one second of data after [preprocessing](signal-pipeline.md).

```yaml
neural:
  models: [cbramod]
  mode: linear
  preprocessing:
    modality: eeg
    resample: 200
  backbones:
    cbramod:
      modality: eeg
      units: V
      overlap: unknown
```

```bash
neureptrace neural-decode eeg.yml --protocol loso --output-dir results/cbramod
```

The CBraMod adapter converts `V` or `uV` to the authors'
[pretraining scale](https://github.com/wjq-learning/CBraMod/blob/main/pretrain_trainer.py)
of 100 microvolts per unit. For all models, `units: model` declares that
the caller has already supplied data in the checkpoint's units, including
the required signal normalization. This setting passes values through. It
does not verify amplitude or reconstruct the original preprocessing.

## Sensor-space checkpoints

For example, given data already prepared for BrainOmni at 256 Hz, add the
following block to a MEG dataset config.

```yaml
neural:
  models: [brainomni]
  backbones:
    brainomni:
      modality: meg
      units: model
      geometry_file: ./meg-channels.json
```

Both BrainOmni and MEG-XL need the measured montage. Provide an ordered
JSON list via `geometry_file`, an inline `chs_info` list, or matching
geometry in `EpochDataset.sensor_geometry`. In Python, use MNE's
`raw.info["chs"]` restricted and ordered to match the data. Each entry
needs `ch_name`, `ch_type` (`eeg`, `mag` or `grad`) or MNE's `kind` and
`coil_type`, and `loc`. Positions occupy `loc[:3]` in metres. MEG needs
a 12-element location including the coil normal at `loc[9:12]`. Preserve
MNE coil types so Braindecode selects the x-axis at `loc[3:6]` for planar
gradiometers. One geometry applies to all epochs. Use only a verified
common montage across subjects.

[BrainOmni](https://braindecode.org/stable/generated/braindecode.models.BrainOmni.html)
expects sensor-type-specific preprocessing.
[MEG-XL](https://braindecode.org/stable/generated/braindecode.models.MEGXL.html)
expects baseline correction and robust scaling in three-second chunks,
clipped to the interval from −5 to 5. Apply any original high-rate filtering
before reduction to 50 Hz. Record how the data were prepared, especially
when a transform uses information outside the scoring window.

## Source-space checkpoint

[MEG-GPT](https://braindecode.org/stable/generated/braindecode.models.MEGGPT.html)
requires the **52 Glasser parcels in the released order**, with signs aligned
and each parcel standardized over the recording. For `neural.backbones.meggpt`
use `modality: source_meg`, `units: model`, `sign_aligned: true` and
`parcel_order` containing the ordered list of 52 names from the reference
parcellation. The adapter compares the supplied order with the dataset. The
caller must verify anatomical correspondence, sign alignment and the data
used to estimate normalization. Sensor-space channels cannot substitute for
source reconstruction. Statistics estimated over the whole target recording
count as target data access and can invalidate a source-only claim.

## Provenance and controls

By default the first pretrained fit downloads the pinned Hub snapshot.
Set `local_files_only: true` for cached weights. A custom `checkpoint` may
be a Hub repository with an optional `revision`, or a local directory such
as `./weights/cbramod` containing `config.json` and `model.safetensors`.
Use the same architecture and input requirements as the selected adapter.
Missing encoder tensors cause an error.

The summary's `model_kwargs` includes the requested and resolved revisions
when available, the initial encoder weight digest, model-card datasets
when present, and the optional user-supplied `pretraining_datasets` list.
Declare `overlap` as `unknown` (default), `possible`, `confirmed` or
`excluded` after a separate audit of evaluation recordings and participants.

The random control uses Braindecode's default architecture without fetching
weights. Tokenizers frozen by Braindecode stay frozen. BrainOmni and MEG-XL
need randomized codebooks in this control to prevent first-batch fitting
and constant token IDs, respectively. With a custom checkpoint, verify that
its architecture still matches the random control.

## Verify the published checkpoints

The regular tests run offline. To check the five published revisions,
install the Braindecode extra and run the following opt-in test from a
checkout. It downloads missing weights from the Hugging Face Hub and
trains all four modes briefly on synthetic signals. Set `HF_HUB_OFFLINE=1`
to use an existing Hub cache.

```bash
NEUREPTRACE_CHECKPOINT_TESTS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m pytest -q tests/test_brain_backbones.py -k published_checkpoint
```

This checks loading, architecture dimensions, optimization, cache reuse
and finite probabilities. Assess scientific performance separately on
held-out participant data.
