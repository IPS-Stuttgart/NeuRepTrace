from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.metaestimators import available_if

from neureptrace.decoding._probabilities import validated_probabilities

DEFAULT_CLASSIFIER_PARAMS = {
    "lasso": 0.005,
    "multiclass-svm": 0.5,
    "multiclass-svm-weighted": 0.5,
    "svm-binary": 0.5,
    "binary-svm": 0.5,
    "random-forest": 100,
    "gradient-boosting": 100,
    "knn": 5,
    "mostFrequentDummy": None,
    "always1Dummy": None,
    "scikit-mlp": (150, 1000),
    "correlation-prototype": None,
    "multinomial-logistic": 1.0,
    "multinomial-logistic-weighted": 1.0,
    "shrinkage-lda": None,
    "xgboost": 100,
    "pytorch-mlp": {
        "hidden_dim": 720,
        "max_epochs": 500,
        "learning_rate": 1e-3,
        "dropout_rate": 0.2,
        "random_seed": 0,
    },
}


@dataclass(frozen=True)
class ClassifierSpec:
    """Factory metadata for classifiers that may or may not fit in builder."""

    builder: Callable[[np.ndarray, np.ndarray, Any, int | None], Any]
    fits_in_builder: bool = False


class CorrelationPrototypeClassifier(ClassifierMixin, BaseEstimator):
    """Classify rows by correlation to class-average feature prototypes."""

    def __init__(self):
        self.classes_: np.ndarray | None = None
        self.prototypes_: np.ndarray | None = None
        self.normalized_prototypes_: np.ndarray | None = None

    def fit(
        self,
        features: Sequence[Sequence[float]] | np.ndarray,
        labels: Sequence | np.ndarray,
        sample_weight: Sequence[float] | np.ndarray | None = None,
    ):
        features = np.asarray(features, dtype=float)
        labels = np.asarray(labels).ravel()
        if features.ndim != 2:
            raise ValueError("features must be a two-dimensional feature matrix.")
        if labels.shape[0] != features.shape[0]:
            raise ValueError("labels must contain one label per feature row.")
        self.classes_ = np.unique(labels)
        if self.classes_.size == 0:
            raise ValueError("At least one class is required.")
        if sample_weight is None:
            self.prototypes_ = np.vstack([np.mean(features[labels == class_label], axis=0) for class_label in self.classes_])
        else:
            sample_weight = np.asarray(sample_weight, dtype=float).reshape(-1)
            if sample_weight.shape[0] != labels.shape[0]:
                raise ValueError("sample_weight must contain one weight per feature row.")
            if not np.all(np.isfinite(sample_weight)) or np.any(sample_weight < 0.0):
                raise ValueError("sample_weight must contain finite non-negative values.")
            prototypes = []
            for class_label in self.classes_:
                class_mask = labels == class_label
                class_weights = sample_weight[class_mask]
                if float(np.sum(class_weights)) <= 0.0:
                    prototypes.append(np.mean(features[class_mask], axis=0))
                else:
                    prototypes.append(np.average(features[class_mask], axis=0, weights=class_weights))
            self.prototypes_ = np.vstack(prototypes)
        self.normalized_prototypes_ = self._row_center_normalize(self.prototypes_)
        return self

    def decision_function(self, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        if self.normalized_prototypes_ is None:
            raise RuntimeError("CorrelationPrototypeClassifier must be fitted before scoring.")
        features = np.asarray(features, dtype=float)
        if features.ndim != 2:
            raise ValueError("features must be a two-dimensional feature matrix.")
        return self._row_center_normalize(features) @ self.normalized_prototypes_.T

    def predict_proba(self, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Return softmax-normalized prototype-correlation probabilities."""
        scores = self.decision_function(features)
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(np.clip(shifted, -50.0, 50.0))
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    def predict(self, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("CorrelationPrototypeClassifier must be fitted before prediction.")
        return self.classes_[np.argmax(self.decision_function(features), axis=1)]

    @staticmethod
    def _row_center_normalize(values: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.ndim != 2:
            raise ValueError("values must be a two-dimensional matrix.")
        centered = values - np.mean(values, axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        return centered / norms


class DecodedLabelClassifier:
    """Expose original labels while fitting the wrapped model on dense integer labels."""

    def __init__(self, model: Any, classes: Sequence | np.ndarray):
        self.model = model
        self.classes_ = np.asarray(classes)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)

    def __getitem__(self, key: Any) -> Any:
        return self.model[key]

    def predict(self, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        return self._decode(np.asarray(self.model.predict(features), dtype=int))

    def decision_function(self, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        if hasattr(self.model, "decision_function"):
            scores = np.asarray(self.model.decision_function(features), dtype=float)
            if scores.ndim == 1 and self.classes_.shape[0] == 2:
                # A binary estimator's one-dimensional margin is score_pos - score_neg.
                return np.column_stack((-0.5 * scores, 0.5 * scores))
            return scores
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.model.predict_proba(features), dtype=float)
        if hasattr(self.model, "forward"):
            return self._torch_logits(features)
        predictions = np.asarray(self.model.predict(features), dtype=int)
        scores = np.zeros((predictions.shape[0], self.classes_.shape[0]), dtype=float)
        for row_index, encoded_label in enumerate(predictions):
            if 0 <= int(encoded_label) < self.classes_.shape[0]:
                scores[row_index, int(encoded_label)] = 1.0
        return scores

    @available_if(lambda self: hasattr(self.model, "predict_proba"))
    def predict_proba(self, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        return validated_probabilities(self.model.predict_proba(features), features, self.classes_)

    def _decode(self, encoded_labels: Sequence[int] | np.ndarray) -> np.ndarray:
        encoded_labels = np.asarray(encoded_labels, dtype=int)
        if np.any(encoded_labels < 0) or np.any(encoded_labels >= self.classes_.shape[0]):
            raise ValueError("Classifier returned an encoded label outside the fitted class range.")
        return self.classes_[encoded_labels]

    def _torch_logits(self, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Install NeuRepTrace with the torch extra to score classifier='pytorch-mlp'.") from exc
        if hasattr(self.model, "eval"):
            self.model.eval()
        with torch.no_grad():
            tensor = torch.tensor(features, dtype=torch.float32)
            logits = self.model.forward(tensor)
        return logits.detach().cpu().numpy()


def __getattr__(name: str) -> Any:
    if name == "MLPClassifierTorch":
        from neureptrace.decoding.torch_models import MLPClassifierTorch

        return MLPClassifierTorch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def should_use_default_classifier_param(classifier_param: Any) -> bool:
    """Return true for legacy NaN placeholders that request default params."""

    try:
        return bool(np.all(np.isnan(classifier_param)))
    except TypeError:
        return False


def get_default_classifier_param(classifier: str) -> Any:
    """Return a defensive copy of the configured default classifier parameter."""

    if classifier in DEFAULT_CLASSIFIER_PARAMS:
        classifier_param = DEFAULT_CLASSIFIER_PARAMS[classifier]
        if isinstance(classifier_param, dict):
            return classifier_param.copy()
        return classifier_param
    raise ValueError(f"Unsupported classifier: {classifier}")


def encode_classifier_labels(labels: Sequence | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode labels as dense integer class ids and return ``(classes, encoded)``."""

    labels = np.asarray(labels).ravel()
    if labels.size == 0:
        raise ValueError("At least one class label is required.")
    classes = np.unique(labels)
    encoded = np.searchsorted(classes, labels).astype(int, copy=False)
    return classes, encoded


def _fit_classifier_model(
    model: Any,
    features: np.ndarray,
    labels: np.ndarray,
    sample_weight: Sequence[float] | np.ndarray | None,
):
    """Fit a registry model, routing sample weights through pipelines when needed."""

    if sample_weight is None:
        model.fit(features, labels)
        return model

    sample_weight = np.asarray(sample_weight, dtype=float).reshape(-1)
    if sample_weight.shape[0] != labels.shape[0]:
        raise ValueError("sample_weight must contain one weight per label.")
    if not np.all(np.isfinite(sample_weight)) or np.any(sample_weight < 0.0):
        raise ValueError("sample_weight must contain finite non-negative values.")

    try:
        model.fit(features, labels, sample_weight=sample_weight)
    except TypeError as exc:
        if not hasattr(model, "steps") or not getattr(model, "steps"):
            raise TypeError(f"{model.__class__.__name__} does not support sample_weight.") from exc
        final_step_name = model.steps[-1][0]
        model.fit(features, labels, **{f"{final_step_name}__sample_weight": sample_weight})
    except ValueError:
        if not hasattr(model, "steps") or not getattr(model, "steps"):
            raise
        final_step_name = model.steps[-1][0]
        model.fit(features, labels, **{f"{final_step_name}__sample_weight": sample_weight})
    return model


def _uses_l1_ratio_logistic_api() -> bool:
    """Return whether scikit-learn expects logistic regularization via ``l1_ratio``."""

    penalty = inspect.signature(LogisticRegression).parameters.get("penalty")
    return penalty is None or penalty.default == "deprecated"


def _logistic_regularization_kwargs(l1_ratio: float) -> dict[str, float | str]:
    """Build version-compatible ``LogisticRegression`` regularization kwargs."""

    l1_ratio = float(l1_ratio)
    if _uses_l1_ratio_logistic_api():
        return {"l1_ratio": l1_ratio}
    if l1_ratio >= 1.0:
        return {"penalty": "l1", "l1_ratio": 1.0}
    if l1_ratio <= 0.0:
        return {"penalty": "l2", "l1_ratio": 0.0}
    return {"penalty": "elasticnet", "l1_ratio": l1_ratio}


_SCIKIT_MLP_PARAM_ERROR = "scikit-mlp classifier_param must contain hidden_layer_size and max_iter."


def _scalar_classifier_param(
    classifier_param: Any,
    *,
    name: str,
    scalar_kind: str,
    boolean_message: str,
) -> Any:
    """Return a scalar classifier parameter without ndarray/boolean coercion."""

    if isinstance(classifier_param, (bool, np.bool_)):
        raise ValueError(boolean_message)
    if isinstance(classifier_param, np.ndarray):
        if np.issubdtype(classifier_param.dtype, np.bool_):
            raise ValueError(boolean_message)
        if classifier_param.ndim != 0:
            raise ValueError(f"{name} must be a scalar {scalar_kind} value.")
        classifier_param = classifier_param.item()
        if isinstance(classifier_param, (bool, np.bool_)):
            raise ValueError(boolean_message)
    return classifier_param


def _positive_float_classifier_param(
    classifier_param: Any,
    *,
    default: float,
    name: str,
    allow_zero: bool = False,
) -> float:
    """Normalize float classifier parameters without bool coercion.

    Most decoder scalar parameters are regularization strengths such as ``C`` and
    therefore must be strictly positive.  ``torch_mlp`` is the exception: its
    scalar ``classifier_param`` is forwarded as weight decay, where zero is a
    valid value to disable the penalty.
    """

    classifier_param = _scalar_classifier_param(
        default if classifier_param is None else classifier_param,
        name=name,
        scalar_kind="numeric",
        boolean_message=f"{name} must be numeric, not boolean.",
    )
    adjective = "non-negative" if allow_zero else "positive"
    try:
        value = float(classifier_param)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a {adjective} finite value.") from exc
    if not np.isfinite(value) or value < 0.0 or (value == 0.0 and not allow_zero):
        raise ValueError(f"{name} must be a {adjective} finite value.")
    return value


def _positive_int_classifier_param(classifier_param: Any, *, name: str) -> int:
    classifier_param = _scalar_classifier_param(
        classifier_param,
        name=name,
        scalar_kind="positive integer",
        boolean_message=f"{name} must be a positive integer, not boolean.",
    )
    try:
        value = float(classifier_param)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if not np.isfinite(value) or not value.is_integer() or value <= 0.0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _normalize_scikit_mlp_classifier_param(classifier_param: Any) -> tuple[int, int]:
    if isinstance(classifier_param, np.ndarray):
        if classifier_param.ndim == 0:
            raise ValueError(_SCIKIT_MLP_PARAM_ERROR)
        classifier_param = classifier_param.tolist()
    if isinstance(classifier_param, (str, bytes)):
        raise ValueError(_SCIKIT_MLP_PARAM_ERROR)
    try:
        values = tuple(classifier_param)
    except TypeError as exc:
        raise ValueError(_SCIKIT_MLP_PARAM_ERROR) from exc
    if len(values) != 2:
        raise ValueError(_SCIKIT_MLP_PARAM_ERROR)
    hidden_layer_size = _positive_int_classifier_param(values[0], name="scikit-mlp hidden_layer_size")
    max_iter = _positive_int_classifier_param(values[1], name="scikit-mlp max_iter")
    return hidden_layer_size, max_iter


def _build_multiclass_svm(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    classifier_param = _positive_float_classifier_param(classifier_param, default=0.5, name="multiclass-svm classifier_param")
    return make_pipeline(StandardScaler(), SVC(C=classifier_param, kernel="linear", random_state=random_state))


def _build_multiclass_svm_weighted(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    classifier_param = _positive_float_classifier_param(classifier_param, default=0.5, name="multiclass-svm-weighted classifier_param")
    return make_pipeline(
        StandardScaler(),
        SVC(C=classifier_param, kernel="linear", class_weight="balanced", random_state=random_state),
    )


def _build_random_forest(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    n_estimators = _positive_int_classifier_param(classifier_param, name="random-forest classifier_param")
    return RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=5, random_state=random_state)


def _build_gradient_boosting(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    n_estimators = _positive_int_classifier_param(classifier_param, name="gradient-boosting classifier_param")
    return GradientBoostingClassifier(n_estimators=n_estimators, random_state=random_state)


def _build_knn(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    requested_neighbors = _positive_int_classifier_param(classifier_param, name="knn classifier_param")
    features = np.asarray(features)
    if features.ndim != 2:
        raise ValueError("knn classifier features must be a two-dimensional matrix.")
    if features.shape[0] < 1:
        raise ValueError("knn classifier requires at least one training sample.")
    return KNeighborsClassifier(n_neighbors=min(requested_neighbors, features.shape[0]))


def _build_most_frequent_dummy(_features: np.ndarray, _labels: np.ndarray, _classifier_param: Any, _random_state: int | None):
    return DummyClassifier(strategy="most_frequent")


def _build_always_one_dummy(_features: np.ndarray, _labels: np.ndarray, _classifier_param: Any, _random_state: int | None):
    return DummyClassifier(strategy="constant", constant=1)


def _build_scikit_mlp(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    hidden_layer_size, max_iter = _normalize_scikit_mlp_classifier_param(classifier_param)
    return MLPClassifier(hidden_layer_sizes=hidden_layer_size, max_iter=max_iter, random_state=random_state)


def _build_correlation_prototype(_features: np.ndarray, _labels: np.ndarray, _classifier_param: Any, _random_state: int | None):
    return CorrelationPrototypeClassifier()


def _build_multinomial_logistic(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    classifier_param = _positive_float_classifier_param(classifier_param, default=1.0, name="multinomial-logistic classifier_param")
    return LogisticRegression(C=classifier_param, max_iter=1000, random_state=random_state)


def _build_multinomial_logistic_weighted(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    classifier_param = _positive_float_classifier_param(classifier_param, default=1.0, name="multinomial-logistic-weighted classifier_param")
    return LogisticRegression(C=classifier_param, class_weight="balanced", max_iter=1000, random_state=random_state)


def _normalize_lda_shrinkage(classifier_param: Any):
    classifier_param = _scalar_classifier_param(
        classifier_param,
        name="shrinkage-lda classifier_param",
        scalar_kind="numeric",
        boolean_message="shrinkage-lda classifier_param must be numeric, not boolean.",
    )
    if classifier_param is None:
        return "auto"
    if isinstance(classifier_param, str) and classifier_param.strip().lower() == "auto":
        return "auto"
    shrinkage = float(classifier_param)
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage-lda classifier_param must be 'auto' or a numeric shrinkage in [0, 1].")
    return shrinkage


def _build_shrinkage_lda(_features: np.ndarray, _labels: np.ndarray, classifier_param: Any, _random_state: int | None):
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=_normalize_lda_shrinkage(classifier_param))


def _build_xgboost(features: np.ndarray, labels: np.ndarray, classifier_param: Any, random_state: int | None):
    n_estimators = _positive_int_classifier_param(classifier_param, name="xgboost classifier_param")
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise ImportError("Install NeuRepTrace with the xgboost extra to use classifier='xgboost'.") from exc
    return xgb.XGBClassifier(n_estimators=n_estimators, eval_metric="mlogloss", random_state=random_state)


def _build_pytorch_mlp_classifier(features: np.ndarray, labels: np.ndarray, classifier_param: dict[str, Any], random_state: int | None):
    return _train_pytorch_mlp(features, labels, classifier_param, random_state=random_state)


CLASSIFIER_REGISTRY = {
    "multiclass-svm": ClassifierSpec(_build_multiclass_svm),
    "multiclass-svm-weighted": ClassifierSpec(_build_multiclass_svm_weighted),
    "random-forest": ClassifierSpec(_build_random_forest),
    "gradient-boosting": ClassifierSpec(_build_gradient_boosting),
    "knn": ClassifierSpec(_build_knn),
    "mostFrequentDummy": ClassifierSpec(_build_most_frequent_dummy),
    "always1Dummy": ClassifierSpec(_build_always_one_dummy),
    "scikit-mlp": ClassifierSpec(_build_scikit_mlp),
    "correlation-prototype": ClassifierSpec(_build_correlation_prototype),
    "multinomial-logistic": ClassifierSpec(_build_multinomial_logistic),
    "multinomial-logistic-weighted": ClassifierSpec(_build_multinomial_logistic_weighted),
    "shrinkage-lda": ClassifierSpec(_build_shrinkage_lda),
    "xgboost": ClassifierSpec(_build_xgboost),
    "pytorch-mlp": ClassifierSpec(_build_pytorch_mlp_classifier, fits_in_builder=True),
}


def train_classifier(
    features: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence | np.ndarray,
    classifier: str,
    classifier_param: Any,
    random_state: int | None = None,
    *,
    registry: dict[str, ClassifierSpec] | None = None,
    sample_weight: Sequence[float] | np.ndarray | None = None,
):
    """Build and fit a classifier from a registry entry."""

    registry = CLASSIFIER_REGISTRY if registry is None else registry
    features = np.asarray(features)
    labels = np.asarray(labels).ravel()
    try:
        classifier_spec = registry[classifier]
    except KeyError as exc:
        supported_classifiers = ", ".join(sorted(registry))
        raise ValueError(f"Unsupported classifier: {classifier}. Supported classifiers: {supported_classifiers}") from exc
    model = classifier_spec.builder(features, labels, classifier_param, random_state)
    if classifier_spec.fits_in_builder:
        if sample_weight is not None:
            raise ValueError(f"classifier='{classifier}' fits in its builder and does not support external sample_weight.")
        return model
    return _fit_classifier_model(model, features, labels, sample_weight)


def train_multiclass_classifier(
    features: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence | np.ndarray,
    classifier: str,
    classifier_param: Any,
    random_state: int | None = None,
    *,
    registry: dict[str, ClassifierSpec] | None = None,
    sample_weight: Sequence[float] | np.ndarray | None = None,
):
    """Train a classifier on dense labels while exposing the original labels."""

    classes, encoded_labels = encode_classifier_labels(labels)
    model = train_classifier(
        features, encoded_labels, classifier, classifier_param, random_state=random_state, registry=registry, sample_weight=sample_weight
    )
    return DecodedLabelClassifier(model, classes)


def train_gradient_boosting(train_features, train_labels, classifier_param: Any, random_state: int | None = None):
    """Train the legacy binary gradient boosting helper used by one-vs-rest decoding."""

    n_estimators = _positive_int_classifier_param(classifier_param, name="gradient_boosting classifier_param")
    model = GradientBoostingClassifier(n_estimators=n_estimators, max_leaf_nodes=21, learning_rate=0.1, random_state=random_state)
    model.fit(train_features, train_labels)
    return model


def train_lasso_logistic(train_features, train_labels, lambda_: float, random_state: int | None = None):
    """Train an L1-regularized logistic model for binary one-vs-rest decoding."""

    lambda_ = _positive_float_classifier_param(lambda_, default=0.005, name="lasso lambda")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1 / lambda_, solver="liblinear", max_iter=1000, random_state=random_state, **_logistic_regularization_kwargs(1.0)),
    )
    model.fit(train_features, train_labels)
    return model


def train_for_stimulus_lasso_glm(train_features, train_labels, lambda_: float, random_state: int | None = None):
    """Backward-compatible alias for the legacy one-vs-rest lasso helper."""

    return train_lasso_logistic(train_features, train_labels, lambda_, random_state=random_state)


def train_binary_svm(train_features, train_labels, box_constraint: float, random_state: int | None = None):
    """Train a linear binary SVM helper for one-vs-rest decoding."""

    box_constraint = _positive_float_classifier_param(box_constraint, default=0.5, name="binary-svm box_constraint")
    model = make_pipeline(StandardScaler(), SVC(C=box_constraint, kernel="linear", random_state=random_state))
    model.fit(train_features, train_labels)
    return model


def _train_pytorch_mlp(features: np.ndarray, labels: np.ndarray, classifier_param: dict[str, Any], random_state: int | None = None):
    random_seed = _resolve_pytorch_random_seed(classifier_param, random_state)
    if random_seed is not None:
        _seed_pytorch_training(random_seed)
    model = _build_pytorch_mlp(features, labels, classifier_param)
    train_loader, val_loader = _build_pytorch_data_loaders(features, labels, random_seed=random_seed)
    trainer = _build_pytorch_trainer(classifier_param, random_seed=random_seed)
    trainer.fit(model, train_loader, val_loader)
    return model


def _resolve_pytorch_random_seed(classifier_param: dict[str, Any], random_state: int | None) -> int | None:
    random_seed = random_state
    if random_seed is None:
        random_seed = classifier_param.get("random_seed")
    return None if random_seed is None else int(random_seed)


def _seed_pytorch_training(random_seed: int) -> None:
    try:
        import pytorch_lightning as pl
    except ImportError as exc:
        raise ImportError("Install NeuRepTrace with the torch extra to use classifier='pytorch-mlp'.") from exc
    pl.seed_everything(random_seed, workers=True)


def _build_pytorch_mlp(features: np.ndarray, labels: np.ndarray, classifier_param: dict[str, Any]):
    try:
        from neureptrace.decoding.torch_models import MLPClassifierTorch
    except ImportError as exc:
        raise ImportError("Install NeuRepTrace with the torch extra to use classifier='pytorch-mlp'.") from exc
    return MLPClassifierTorch(
        features.shape[1],
        int(classifier_param["hidden_dim"]),
        len(np.unique(labels)),
        learning_rate=classifier_param["learning_rate"],
        dropout_rate=classifier_param["dropout_rate"],
    )


def _build_pytorch_data_loaders(features, labels, *, random_seed: int | None = None):
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install NeuRepTrace with the torch extra to use classifier='pytorch-mlp'.") from exc
    train_dataset, val_dataset = _split_pytorch_dataset(torch, features, labels, random_seed)
    train_generator = _build_torch_generator(torch, random_seed)
    return (
        torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=True, generator=train_generator),
        torch.utils.data.DataLoader(val_dataset, batch_size=8, shuffle=False),
    )


def _split_pytorch_dataset(torch: Any, features, labels, random_seed: int | None):
    full_dataset = torch.utils.data.TensorDataset(torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.long))
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    return torch.utils.data.random_split(full_dataset, [train_size, val_size], generator=_build_torch_generator(torch, random_seed))


def _build_torch_generator(torch: Any, random_seed: int | None):
    if random_seed is None:
        return None
    generator = torch.Generator()
    generator.manual_seed(int(random_seed))
    return generator


def _build_pytorch_trainer(classifier_param: dict[str, Any], *, random_seed: int | None = None):
    try:
        import pytorch_lightning as pl
    except ImportError as exc:
        raise ImportError("Install NeuRepTrace with the torch extra to use classifier='pytorch-mlp'.") from exc
    return pl.Trainer(
        max_epochs=int(classifier_param["max_epochs"]),
        default_root_dir=r"lightning_logs",
        callbacks=[pl.callbacks.EarlyStopping(monitor="val_loss", patience=10)],
        deterministic=random_seed is not None,
    )


def prediction_scores(model: Any, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return one confidence-like score per row from common classifier APIs."""

    features = np.asarray(features, dtype=float)
    if features.ndim != 2:
        raise ValueError("features must be a two-dimensional feature matrix.")
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(features), dtype=float)
        if scores.ndim == 1:
            return np.abs(scores)
        return np.max(scores, axis=1)
    if hasattr(model, "predict_proba"):
        return np.max(np.asarray(model.predict_proba(features), dtype=float), axis=1)
    return np.full(features.shape[0], np.nan, dtype=float)


def _positive_class_vector(values: Sequence[float] | np.ndarray, *, source: str) -> np.ndarray:
    scores = np.asarray(values, dtype=float)
    if scores.ndim == 1:
        return scores
    if scores.ndim != 2:
        raise ValueError(f"{source} must return a one- or two-dimensional score array.")
    if scores.shape[1] < 2:
        raise ValueError(f"{source} must expose at least two class columns for positive-class scoring.")
    return scores[:, 1]


def positive_class_score(model: Any, features: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return a binary model's score for the positive class."""

    features = np.asarray(features, dtype=float)
    if features.ndim != 2:
        raise ValueError("features must be a two-dimensional feature matrix.")
    if hasattr(model, "decision_function"):
        return _positive_class_vector(model.decision_function(features), source="decision_function")
    if hasattr(model, "predict_proba"):
        return _positive_class_vector(model.predict_proba(features), source="predict_proba")
    return np.asarray(model.predict(features), dtype=float).reshape(-1)
