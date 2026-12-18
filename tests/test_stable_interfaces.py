"""Compatibility checks for the entry points documented for 1.x."""

import inspect
from importlib import import_module
from operator import attrgetter
from pathlib import Path

import pytest


# Record how users can call the 1.0 entry points. Accept extra optional
# arguments, but fail if an existing call gains a new required argument.
CONTRACT = (
    ("decoding", "make_decoder", 1,
     "max_iter emission_mode feature_preprocessor pca_components tune_hyperparameters "
     "tuning_cv tuning_scoring tuning_c_grid classifier_param random_state"),
    ("decoding", "predict_emission_probabilities", 2, "emission_mode"),
    ("neural_decode", "evaluate_neural_decoders", 1,
     "label_column group_column models protocol folds run_column trial_filter tmin tmax "
     "window_ms step_ms epochs batch_size learning_rate seed device preprocessing augmentation "
     "backbones mode cache_dir shots trial_id_column calibration"),
    ("observations", "ProbabilityObservationTable.from_decoded_fold", 0,
     "probabilities test_labels predictions class_names test_indices fold decoder backend "
     "emission_mode time original_indices subject session_values group_values split_id seed "
     "train_time window_start window_stop calibration_fold preprocessing_hash model_hash"),
    ("observations", "ProbabilityObservationTable.to_csv", 2, ""),
    ("observation_schema", "read_validated_probability_observations", 1,
     "profile probability_tolerance require_normalized normalize add_defaults identifier_columns"),
    ("observation_schema", "validate_probability_observations", 1,
     "profile probability_tolerance require_normalized group_columns stream_columns"),
    ("evidence_scores", "score_evidence", 1,
     "prior reference reference_decoder class_groups windows contrasts include_times floor"),
    ("evidence_refits", "permutation_refits", 2,
     "label_column group_column n_permutations model_seed permutation_seed block_columns trial_filter trial_id_column"),
    ("evidence_refits", "neural_refits", 1, "n_permutations permutation_seed block_columns overrides"),
    ("evidence_statistics", "infer_evidence", 1, "method alternative n_permutations n_bootstrap alpha seed null_effects"),
    ("evidence", "analyze_evidence", 1, "method alternative n_permutations n_bootstrap alpha seed refits"),
    ("evidence", "EvidenceResult.write", 2, "plot"),
)


REQUIRED_KEYWORDS = {
    "evaluate_neural_decoders": "label_column",
    "ProbabilityObservationTable.from_decoded_fold": (
        "probabilities test_labels predictions class_names test_indices fold decoder backend emission_mode time"
    ),
    "permutation_refits": "label_column group_column n_permutations",
    "neural_refits": "n_permutations",
}


@pytest.mark.parametrize("module, name, positional, keywords", CONTRACT)
def test_stable_python_call(module, name, positional, keywords):
    target = import_module(f"neureptrace.{module}")
    entry = attrgetter(name)(target)
    signature = inspect.signature(entry)
    assert set(keywords.split()) <= signature.parameters.keys()
    signature.bind(*([None] * positional), **dict.fromkeys(keywords.split()))
    required = REQUIRED_KEYWORDS.get(name, "").split()
    minimum = 0 if name == "make_decoder" else positional
    signature.bind(*([None] * minimum), **dict.fromkeys(required))
    policy = (Path(__file__).parents[1] / "docs" / "compatibility.md").read_text(encoding="utf-8")
    assert f"`{name.split('.')[-1]}`" in policy or f"`{name}`" in policy


@pytest.mark.parametrize("module, name", [
    *((module, name) for module, name, _, _ in CONTRACT),
    ("mne_time_decode", "run_time_resolved_decode"),
    ("mne_time_decode_foldlocal", "run_time_resolved_decode"),
    ("mne_time_decode_ensemble", "run_time_resolved_decode"),
])
def test_entry_point_implementation_comes_from_its_own_module(module, name):
    # A wrapper installed at import time can keep __module__ and __name__
    # via functools.wraps. Check where its code was defined instead.
    target = import_module(f"neureptrace.{module}")
    entry = attrgetter(name)(target)
    assert Path(inspect.getsourcefile(entry)).resolve() == Path(target.__file__).resolve()
