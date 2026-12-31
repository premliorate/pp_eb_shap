"""Independent pre-ingestion smoke gate on the existing held-out Covertype split."""

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LinearSVC
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array

from experiments.common import RESULTS, session, write_json
from src.data_pipeline import FEATURES, read_data
from src.model_extractors import extract_model

if __name__ == "__main__":
    audit = {}
    with session("BD23 extractors", 4) as spark:
        cols = FEATURES[:10]
        train = read_data(spark, "splits").where("split='train'").orderBy("row_id").limit(12000)
        test = read_data(spark, "parity")
        for kind, clf in [
            ("svc", LinearSVC(maxIter=12, regParam=0.05)),
            ("gbt", GBTClassifier(maxIter=6, maxDepth=3, seed=2026)),
        ]:
            fitted = Pipeline(
                stages=[
                    VectorAssembler(inputCols=cols, outputCol="v"),
                    StandardScaler(withMean=True, inputCol="v", outputCol="features"),
                    clf,
                ]
            ).fit(train)
            f = extract_model(fitted)
            target = vector_to_array("rawPrediction" if kind == "svc" else "probability")[1]
            data = np.array(
                list(map(tuple, fitted.transform(test).select(*cols, target).toLocalIterator()))
            )
            scores = (f.margin if kind == "svc" else f)(data[:, :-1])
            err = float(abs(data[:, -1] - scores).max())
            assert len(scores) == 1000 and err < 1e-6
            audit[kind] = dict(n=len(scores), max_error=err)
    print(audit)
    write_json(RESULTS / "phase6" / "extractor_gate.json", audit)
