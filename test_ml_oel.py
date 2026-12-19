#!/usr/bin/env python3
"""Unit tests for the Predictive Analytics System (OEL, SE-6604).

Covers the critical components named in the OEL brief: DataHandler
(loading, missing values, duplicates), FeatureEngineer (scaling,
new features), ModelTrainer (model lookup and training), Evaluator
(metrics and the division-by-zero guard) and MLPipeline (end-to-end).

Run:  python -m unittest test_ml_oel -v
"""
import os
import unittest

import numpy as np
import pandas as pd

from ml_pipeline import (
    DataHandler, FeatureEngineer, ModelTrainer, Evaluator, MLPipeline,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CANCER_CSV = os.path.join(HERE, "breast_cancer.csv")
HOUSING_CSV = os.path.join(HERE, "california_housing.csv")


def small_frame():
    return pd.DataFrame({
        "a": [1.0, 2.0, np.nan, 4.0, 5.0, 5.0],
        "b": [10.0, 20.0, 30.0, 40.0, 50.0, 50.0],
        "target": [0, 0, 1, 1, 0, 0],
    })


class TestDataHandler(unittest.TestCase):

    def test_load_valid_csv(self):
        handler = DataHandler()
        df = handler.load_csv(CANCER_CSV)
        self.assertEqual(df.shape, (569, 31))
        self.assertIn("target", df.columns)

    def test_load_missing_file_raises(self):
        handler = DataHandler()
        with self.assertRaises(FileNotFoundError) as ctx:
            handler.load_csv("no_such_file.csv")
        self.assertIn("not found", str(ctx.exception))

    def test_load_non_csv_raises(self):
        path = os.path.join(HERE, "notes_test.txt")
        with open(path, "w") as f:
            f.write("not a csv file")
        try:
            handler = DataHandler()
            with self.assertRaises(ValueError):
                handler.load_csv(path)
        finally:
            os.remove(path)

    def test_load_empty_csv_raises(self):
        path = os.path.join(HERE, "empty_test.csv")
        with open(path, "w") as f:
            f.write("")
        try:
            with self.assertRaises(ValueError):
                DataHandler().load_csv(path)
        finally:
            os.remove(path)

    def test_handle_missing_values_fills(self):
        df = DataHandler.handle_missing_values(small_frame())
        self.assertFalse(df.isna().any().any())
        # median of [1, 2, 4, 5, 5] is 4.0
        self.assertEqual(df.loc[2, "a"], 4.0)

    def test_handle_missing_empty_raises(self):
        with self.assertRaises(ValueError):
            DataHandler.handle_missing_values(pd.DataFrame())

    def test_remove_duplicates(self):
        df, removed = DataHandler.remove_duplicates(small_frame())
        self.assertEqual(removed, 1)
        self.assertEqual(len(df), 5)

    def test_split_sizes(self):
        df = small_frame()
        X_train, X_test, y_train, y_test = DataHandler.split(
            df[["a", "b"]], df["target"], test_size=0.2, random_state=42)
        self.assertEqual(len(X_train) + len(X_test), 6)
        self.assertEqual(len(X_test), 2)

    def test_split_empty_raises(self):
        with self.assertRaises(ValueError):
            DataHandler.split(pd.DataFrame(), pd.Series(dtype=float))


class TestFeatureEngineer(unittest.TestCase):

    def test_scale_zero_mean_unit_variance(self):
        eng = FeatureEngineer()
        X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
        X_train, _ = eng.scale_features(X, X)
        self.assertTrue(np.allclose(X_train.mean(axis=0), 0.0, atol=1e-8))
        self.assertTrue(np.allclose(X_train.std(axis=0), 1.0, atol=1e-8))

    def test_add_features_housing(self):
        df = pd.DataFrame({
            "AveRooms": [5.0, 6.0],
            "AveBedrms": [1.0, 1.5],
            "AveOccup": [2.5, 3.0],
            "MedInc": [4.0, 6.0],
        })
        out = FeatureEngineer.add_features(df)
        self.assertAlmostEqual(out.loc[0, "bedrooms_ratio"], 0.2)
        self.assertAlmostEqual(out.loc[1, "rooms_per_person"], 2.0)
        self.assertAlmostEqual(out.loc[0, "income_per_occupant"], 1.6)

    def test_encode_categorical(self):
        eng = FeatureEngineer()
        df = pd.DataFrame({"ocean": ["NEAR BAY", "INLAND", "NEAR BAY"]})
        out = eng.encode_categorical(df, ["ocean"])
        self.assertTrue(pd.api.types.is_numeric_dtype(out["ocean"]))
        self.assertEqual(out.loc[0, "ocean"], out.loc[2, "ocean"])


class TestModelTrainer(unittest.TestCase):

    def test_unknown_model_raises(self):
        trainer = ModelTrainer()
        with self.assertRaises(ValueError):
            trainer.get_model("Not A Model", "classification")

    def test_unknown_task_raises(self):
        trainer = ModelTrainer()
        with self.assertRaises(ValueError):
            trainer.get_model("SVM", "clustering")

    def test_train_all_classification(self):
        df = pd.read_csv(CANCER_CSV)
        X = df.drop(columns=["target"]).values[:200]
        y = df["target"].values[:200]
        trainer = ModelTrainer()
        models = trainer.train_all(X, y, "classification",
                                   names=["Logistic Regression",
                                          "Naive Bayes", "KNN"])
        self.assertEqual(set(models), {"Logistic Regression",
                                       "Naive Bayes", "KNN"})
        preds = trainer.predict(models["Naive Bayes"], X[:5])
        self.assertEqual(len(preds), 5)

    def test_predict_without_model_raises(self):
        with self.assertRaises(ValueError):
            ModelTrainer.predict(None, [[1, 2, 3]])


class TestEvaluator(unittest.TestCase):

    def test_classification_metrics_in_range(self):
        y_true = [0, 1, 1, 0, 1, 1, 0, 0]
        y_pred = [0, 1, 1, 0, 0, 1, 0, 1]
        res = Evaluator.evaluate_classification(y_true, y_pred)
        for key in ("Accuracy", "Precision", "Recall", "F1-Score"):
            self.assertGreaterEqual(res[key], 0.0)
            self.assertLessEqual(res[key], 1.0)
        self.assertAlmostEqual(res["Accuracy"], 0.75)

    def test_classification_empty_raises(self):
        with self.assertRaises(ValueError):
            Evaluator.evaluate_classification([], [])

    def test_regression_metrics_non_negative(self):
        y_true = [1.0, 2.0, 3.0, 4.0]
        y_pred = [1.1, 1.9, 3.2, 3.8]
        res = Evaluator.evaluate_regression(y_true, y_pred)
        self.assertGreaterEqual(res["RMSE"], 0.0)
        self.assertGreaterEqual(res["MAE"], 0.0)
        self.assertGreater(res["R2"], 0.9)

    def test_regression_empty_raises(self):
        with self.assertRaises(ValueError):
            Evaluator.evaluate_regression([], [])

    def test_safe_divide_zero(self):
        self.assertEqual(Evaluator.safe_divide(5, 0), 0.0)
        self.assertAlmostEqual(Evaluator.safe_divide(6, 3), 2.0)


class TestMLPipeline(unittest.TestCase):

    def test_run_classification_subset(self):
        pipe = MLPipeline(CANCER_CSV, HOUSING_CSV)
        table = pipe.run_classification(names=["Logistic Regression",
                                               "Naive Bayes"])
        self.assertEqual(table.shape[0], 2)
        self.assertIn("Accuracy", table.columns)
        self.assertIn("F1-Score", table.columns)
        self.assertGreater(table["Accuracy"].max(), 0.85)

    def test_run_clustering(self):
        pipe = MLPipeline(CANCER_CSV, HOUSING_CSV)
        res = pipe.run_clustering(k_range=range(1, 6), n_clusters=2)
        self.assertGreater(res["silhouette_score"], 0.0)
        self.assertEqual(len(res["explained_variance_ratio"]), 2)
        self.assertEqual(sum(res["cluster_sizes"].values()), 569)


if __name__ == "__main__":
    unittest.main(verbosity=2)
