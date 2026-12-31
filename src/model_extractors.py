"""Extract binary MLlib pipelines into picklable, vectorized probability scorers."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class FlatTree:
    left: np.ndarray
    right: np.ndarray
    feat: np.ndarray
    thresh: np.ndarray
    prob_pos: np.ndarray

    def score(self, x):
        # Leaf pointers reference themselves. Advance all rows one level at a time.
        at = np.zeros(len(x), dtype=np.int32)
        rows = np.arange(len(x))
        while np.any(self.feat[at] >= 0):
            go_left = x[rows, self.feat[at]] <= self.thresh[at]
            at = np.where(go_left, self.left[at], self.right[at])
        return self.prob_pos[at]


def flatten_tree(tree) -> FlatTree:
    nodes = []

    def visit(node):
        index = len(nodes)
        nodes.append(None)
        if node.numDescendants() == 0:
            counts = np.asarray(list(node.impurityStats().stats()), dtype=np.float64)
            if counts.shape != (2,) or counts.sum() <= 0:
                raise ValueError("Expected a nonempty binary leaf")
            nodes[index] = (index, index, -1, 0.0, counts[1] / counts.sum())
        else:
            split = node.split()
            if split.getClass().getSimpleName() != "ContinuousSplit":
                raise ValueError("Only continuous numeric splits are supported")
            nodes[index] = (visit(node.leftChild()), visit(node.rightChild()),
                            split.featureIndex(), split.threshold(), 0.0)
        return index

    visit(tree._java_obj.rootNode())
    return FlatTree(*(np.ascontiguousarray(col, dtype=np.int32 if i < 3 else np.float64)
                      for i, col in enumerate(zip(*nodes))))


@dataclass(frozen=True)
class NumpyPredictor:
    offset: np.ndarray
    scale: np.ndarray
    kind: str
    params: tuple

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.scale):
            raise ValueError(f"Expected a matrix with {len(self.scale)} columns")
        x = (x - self.offset) * self.scale
        if self.kind == "lr":
            weights, intercept = self.params
            return expit(x @ weights + intercept)
        if self.kind == "rf":
            total = np.zeros(len(x), dtype=np.float64)
            for tree in self.params:
                total += tree.score(x)
            return total / len(self.params)
        if self.kind == "mlp":
            for weights, bias in self.params[:-1]:
                x = expit(x @ weights.T + bias)
            weights, bias = self.params[-1]
            logits = x @ weights.T + bias
            return expit(logits[:, 1] - logits[:, 0])  # two-class softmax
        raise ValueError(self.kind)


def mlp_layers(model):
    # Spark stores each affine matrix in column-major order, then its bias.
    flat = model.weights.toArray()
    layers = model.getLayers()
    params = []
    start = 0
    for n_in, n_out in zip(layers, layers[1:]):
        end = start + n_in * n_out
        weights = flat[start:end].reshape((n_out, n_in), order="F")
        params.append((weights, flat[end:end + n_out]))
        start = end + n_out
    if start != flat.size or layers[-1] != 2:
        raise ValueError("Invalid binary MLP layout")
    return tuple(params)


def extract_model(pipeline) -> NumpyPredictor:
    """Input arrays follow the VectorAssembler's scalar input column order."""
    from pyspark.ml.classification import (
        LogisticRegressionModel, MultilayerPerceptronClassificationModel,
        RandomForestClassificationModel,
    )
    from pyspark.ml.feature import StandardScalerModel, VectorAssembler

    stages = list(pipeline.stages)
    model = stages.pop()
    if model.numClasses != 2:
        raise ValueError("Only binary classifiers are supported")
    offset = np.zeros(model.numFeatures)
    scale = np.ones(model.numFeatures)
    if stages and isinstance(stages[-1], StandardScalerModel):
        scaler = stages.pop()
        if scaler.getWithMean():
            offset = scaler.mean.toArray()
        if scaler.getWithStd():
            std = scaler.std.toArray()
            scale = np.divide(1.0, std, out=np.zeros_like(std), where=std != 0)
    if stages and isinstance(stages[-1], VectorAssembler):
        stages.pop()
    if stages:
        raise ValueError("Unsupported pipeline preprocessing")

    if isinstance(model, LogisticRegressionModel):
        return NumpyPredictor(offset, scale, "lr", (model.coefficients.toArray(), model.intercept))
    if isinstance(model, RandomForestClassificationModel):
        return NumpyPredictor(offset, scale, "rf", tuple(flatten_tree(t) for t in model.trees))
    if isinstance(model, MultilayerPerceptronClassificationModel):
        return NumpyPredictor(offset, scale, "mlp", mlp_layers(model))
    from pyspark.ml.classification import GBTClassificationModel, LinearSVCModel
    if isinstance(model, LinearSVCModel):
        if model.getThreshold() != 0:
            raise ValueError("BD-23 assumes the default zero decision threshold")
        return MarginPredictor(offset, scale, "svc", (model.coefficients.toArray(), model.intercept))
    if isinstance(model, GBTClassificationModel):
        trees = tuple(regression_tree(t) for t in model.trees)
        return MarginPredictor(offset, scale, "gbt", (np.array(model.treeWeights), trees))
    raise TypeError(type(model))


@dataclass(frozen=True)
class MarginPredictor(NumpyPredictor):
    """Spark rawPrediction[1]. SVM outputs a bounded ranking score, not a calibration."""

    def margin(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.scale.size:
            raise ValueError("Feature matrix does not match classifier")
        x = (x - self.offset) * self.scale
        weights, terms = self.params
        if self.kind == "svc":
            return x @ weights + terms
        score = np.zeros(len(x))
        for weight, tree in zip(weights, terms, strict=True):
            score += weight * tree.score(x)
        return score

    def __call__(self, x):
        margin = self.margin(x)
        if self.kind == "gbt":
            return expit(2.0 * margin)
        return np.clip(expit(margin), np.nextafter(0., 1.), np.nextafter(1., 0.))


def regression_tree(tree):
    """GBT trees predict signed real residuals, unlike RF class distributions."""
    nodes = []

    def visit(node):
        i = len(nodes)
        nodes.append(None)
        if node.numDescendants() == 0:
            nodes[i] = (i, i, -1, 0., node.prediction())
        else:
            split = node.split()
            if split.getClass().getSimpleName() != "ContinuousSplit":
                raise ValueError("Pass numeric columns without nominal Spark metadata")
            nodes[i] = (visit(node.leftChild()), visit(node.rightChild()),
                        split.featureIndex(), split.threshold(), 0.)
        return i

    visit(tree._java_obj.rootNode())
    return FlatTree(*(np.ascontiguousarray(col, dtype=np.int32 if j < 3 else np.float64)
                      for j, col in enumerate(zip(*nodes))))
