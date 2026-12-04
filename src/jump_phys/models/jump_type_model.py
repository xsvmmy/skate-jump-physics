"""Fitted jump-type classifier: the model container, estimator wrappers, classify, save/load.

The features and the probability -> label step are pure and live in
``jump_phys.detection.jump_type``; this module only applies a fitted estimator (any
object with ``predict_proba(X)`` and ``classes_``, e.g. a scikit-learn classifier).

File format (``save_model``): two consecutive pickles in one file, a small header of plain
Python types (format, format version, scikit-learn version) and then the JumpTypeModel. The
header is read with a restricted unpickler first, so a version mismatch is refused before any
estimator object is unpickled. Files written before this format (jump_type_v1.pkl, a bare
JumpTypeModel pickled from ``jump_phys.detection.jump_type``) are still readable; their
version is checked from ``model.info["sklearn"]`` after loading.
"""

from __future__ import annotations

import copy
import io
import pickle
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from jump_phys.detection.jump_type import (
    JUMP_TYPES,
    TYPE_GROUPS,
    JumpTypeParams,
    JumpTypePrediction,
    combo_gaps,
    feature_matrix,
    jump_type_features,
    label_probabilities,
    type_group,
)
from jump_phys.types import JumpEvent, PoseFrame

FORMAT = "jump_phys.jump_type_model"
# Files saved by the research project (same layout, other package name).
_FORMATS = {FORMAT, "jump_detector.jump_type_model"}
FORMAT_VERSION = 1


@dataclass
class JumpTypeModel:
    """A fitted classifier plus what classify needs to use it.

    estimator: any object with predict_proba(X) and classes_ (e.g. a scikit-learn pipeline);
    feature_names: the columns it was trained on, in order; temperature: softmax temperature
    fitted on out-of-fold predictions (1.0 = raw probabilities); params: the feature
    parameters the model was trained with (canonicalize in particular)."""

    estimator: object
    feature_names: list[str]
    temperature: float = 1.0
    params: JumpTypeParams = field(default_factory=JumpTypeParams)
    info: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------- classify


def classify_features(
    features: Sequence[dict[str, float]], model: JumpTypeModel
) -> list[JumpTypePrediction]:
    """Predictions for precomputed feature dicts (missing names -> NaN). Probabilities are
    keyed in JUMP_TYPES order."""
    X = feature_matrix(features, model.feature_names)
    return label_probabilities(
        model.estimator.predict_proba(X),
        model.estimator.classes_,
        model.temperature,
        model.params.uncertain_min_prob,
    )


def classify(
    poses: Sequence[PoseFrame],
    event: JumpEvent,
    model: JumpTypeModel,
    events: Sequence[JumpEvent] | None = None,
) -> JumpTypePrediction:
    """Jump type of one detected jump. events: all detected jumps of the clip (for the
    combination cue); None if only this one is known."""
    prm = model.params
    gaps = combo_gaps(events, event, prm.combo_cap_s) if events else (None, None)
    feats = jump_type_features(poses, event.takeoff_s, event.landing_s, *gaps, params=prm)
    return classify_features([feats], model)[0]


# ------------------------------------------------------------------------ estimator glue
# Plain-python wrappers around unfitted scikit-learn-style prototypes (deep-copied before
# fitting).


class MeanEnsemble:
    """Mean of the members' predict_proba (all members see the same classes)."""

    def __init__(self, members: Sequence[object]) -> None:
        self.members = list(members)

    def fit(self, X: np.ndarray, y: np.ndarray) -> MeanEnsemble:
        self.fitted_ = [copy.deepcopy(m).fit(X, y) for m in self.members]
        self.classes_ = np.asarray(self.fitted_[0].classes_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), len(self.classes_)))
        for m in self.fitted_:
            p = m.predict_proba(X)
            for k, c in enumerate(m.classes_):
                out[:, list(self.classes_).index(c)] += p[:, k]
        return out / len(self.fitted_)


class HierarchicalClassifier:
    """Axel vs rest -> toe vs edge (TYPE_GROUPS) -> type within the group.

    P(type) = P(group) * P(type | group); every node is a deep copy of ``prototype``. Rare
    classes (Lo, S) share the whole edge node instead of competing with T and A."""

    def __init__(self, prototype: object) -> None:
        self.prototype = prototype

    def _fit_node(self, X: np.ndarray, y: np.ndarray):
        classes = np.unique(y)
        if len(classes) == 1:
            return str(classes[0])
        return copy.deepcopy(self.prototype).fit(X, y)

    def fit(self, X: np.ndarray, y: np.ndarray) -> HierarchicalClassifier:
        y = np.asarray(y).astype(str)
        grp = np.array([type_group(t) for t in y])
        self.nodes_ = {"group": self._fit_node(X, grp)}
        for g in TYPE_GROUPS:
            m = grp == g
            if m.any():
                self.nodes_[g] = self._fit_node(X[m], y[m])
        self.classes_ = np.array([t for t in JUMP_TYPES if t in set(y)])
        return self

    @staticmethod
    def _node_proba(node, X: np.ndarray) -> dict[str, np.ndarray]:
        if isinstance(node, str):
            return {node: np.ones(len(X))}
        p = node.predict_proba(X)
        return {str(c): p[:, k] for k, c in enumerate(node.classes_)}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        pg = self._node_proba(self.nodes_["group"], X)
        out = np.zeros((len(X), len(self.classes_)))
        cls = list(self.classes_)
        for g, pgv in pg.items():
            for t, pt in self._node_proba(self.nodes_[g], X).items():
                out[:, cls.index(t)] += pgv * pt
        return out


# ------------------------------------------------------------------------------ save/load


class ModelVersionError(RuntimeError):
    """The stored model was fitted with a different scikit-learn version than installed."""


def _sklearn_version() -> str | None:
    try:
        import sklearn
    except ImportError:  # models without scikit-learn estimators
        return None
    return sklearn.__version__


# Classes that lived in jump_phys.detection.jump_type before the move (v1 pickles).
_LEGACY_MODULE = "jump_phys.detection.jump_type"
_MOVED = {"JumpTypeModel", "MeanEnsemble", "HierarchicalClassifier"}


class _HeaderUnpickler(pickle.Unpickler):
    """Plain builtins only: the header must not construct any class."""

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f"header may not reference {module}.{name}")


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        # Model files trained in the research project reference its package name.
        if module == "jump_detector" or module.startswith("jump_detector."):
            module = "jump_phys" + module[len("jump_detector") :]
        if module == _LEGACY_MODULE and name in _MOVED:
            module = __name__
        return super().find_class(module, name)


def save_model(model: JumpTypeModel, path: str | Path) -> None:
    """Write model with a version header (see module doc). The recorded scikit-learn
    version is the installed one, also stored in model.info["sklearn"]."""
    ver = _sklearn_version()
    model.info.setdefault("sklearn", ver)
    header = {"format": FORMAT, "format_version": FORMAT_VERSION, "sklearn": ver}
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(header, fh, protocol=pickle.HIGHEST_PROTOCOL)
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _check_version(stored: str | None, path: Path) -> None:
    have = _sklearn_version()
    if stored is not None and stored != have:
        raise ModelVersionError(
            f"{path} was fitted with scikit-learn {stored}, but {have} is installed. "
            f"Install scikit-learn=={stored} or refit the model "
            "(scripts/fit_jump_type.py); pickled estimators are not portable across "
            "scikit-learn versions."
        )


def load_model(path: str | Path) -> JumpTypeModel:
    """Load a JumpTypeModel written by save_model (or a legacy v1 pickle).

    Refuses with ModelVersionError when the stored scikit-learn version differs from the
    installed one. SECURITY: this unpickles the file, which can execute arbitrary code; only
    load trusted local files (models you fitted yourself), never downloaded or user-supplied
    ones."""
    path = Path(path)
    data = path.read_bytes()
    fh = io.BytesIO(data)
    try:
        header = _HeaderUnpickler(fh).load()
    except pickle.UnpicklingError:
        header = None  # legacy: the first object is the model itself
    if isinstance(header, dict) and header.get("format") in _FORMATS:
        if header.get("format_version") != FORMAT_VERSION:
            raise ModelVersionError(
                f"{path}: model file format {header.get('format_version')} is not "
                f"supported (expected {FORMAT_VERSION})"
            )
        _check_version(header.get("sklearn"), path)
        model = _ModelUnpickler(fh).load()
    else:
        model = _ModelUnpickler(io.BytesIO(data)).load()
        if not isinstance(model, JumpTypeModel):
            raise TypeError(f"{path} does not contain a JumpTypeModel")
        _check_version(model.info.get("sklearn"), path)
    if not isinstance(model, JumpTypeModel):
        raise TypeError(f"{path} does not contain a JumpTypeModel")
    return model


__all__ = [
    "HierarchicalClassifier",
    "JumpTypeModel",
    "MeanEnsemble",
    "ModelVersionError",
    "classify",
    "classify_features",
    "load_model",
    "save_model",
]
