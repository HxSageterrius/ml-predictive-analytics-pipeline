#!/usr/bin/env python3
"""Machine Learning-based Predictive Analytics System.

Open Ended Lab (Level 1) - Course SE-6604 Machine Learning,
BSSE 6th Semester, Fall 2026, Lahore Garrison University.
Instructor: Mr. Farhan Sarwar.
Student: Hafiz Muhammad Hamza Khalid (FA-2023-BSCS-283).

The system is organised into the six classes required by the OEL brief:

    DataHandler     -> load a dataset (CSV format) and preprocess it
    FeatureEngineer -> scaling, encoding and new-feature creation
    ModelTrainer    -> train the required ML algorithms
    Evaluator       -> evaluation metrics and model comparison
    Visualizer      -> result plots (saved as PNG files)
    MLPipeline      -> the end-to-end workflow that ties it together

Datasets (both real, both loaded from CSV files as the brief requires):
    * Breast Cancer Wisconsin (UCI, via scikit-learn) - classification
    * California Housing (via scikit-learn)           - regression
Clustering (K-Means + PCA) is run on the Breast Cancer features.
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score,
)

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# DataHandler
# ---------------------------------------------------------------------------
class DataHandler:
    """Load a dataset from a CSV file and prepare it for modelling."""

    def __init__(self, filepath=None):
        self.filepath = filepath
        self.data = None

    def load_csv(self, filepath=None):
        """Load a CSV file into a pandas DataFrame.

        Raises:
            FileNotFoundError: the file does not exist.
            ValueError: the file is not a CSV, is empty, or cannot be parsed.
        """
        path = filepath or self.filepath
        if path is None:
            raise ValueError(
                "No dataset path was given. Pass a CSV file path to load_csv().")
        if not os.path.exists(path):
            raise FileNotFoundError(
                "Dataset file not found: %s. Check the file path and "
                "make sure the CSV file is in the same folder as the "
                "notebook." % path)
        if not str(path).lower().endswith(".csv"):
            raise ValueError(
                "Invalid file format: %s. Only CSV files are accepted "
                "(the OEL brief requires datasets in CSV format)." % path)
        try:
            self.data = pd.read_csv(path)
        except Exception as exc:
            raise ValueError(
                "Could not read %s as a CSV file: %s" % (path, exc))
        if self.data.empty:
            raise ValueError("The CSV file %s is empty." % path)
        self.filepath = path
        return self.data

    @staticmethod
    def handle_missing_values(df, strategy="median"):
        """Fill missing values (numeric -> median/mean, text -> mode).

        Raises ValueError on an empty DataFrame.
        """
        if df is None or df.empty:
            raise ValueError(
                "Cannot handle missing values: the DataFrame is empty.")
        df = df.copy()
        for col in df.columns:
            if df[col].isna().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    fill = (df[col].median() if strategy == "median"
                            else df[col].mean())
                else:
                    fill = df[col].mode().iloc[0]
                df[col] = df[col].fillna(fill)
        return df

    @staticmethod
    def remove_duplicates(df):
        """Drop duplicated rows and report how many were removed."""
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        return df, before - len(df)

    @staticmethod
    def detect_outliers_iqr(df, column):
        """Boolean mask of outliers in one column (1.5 x IQR rule)."""
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        return (df[column] < q1 - 1.5 * iqr) | (df[column] > q3 + 1.5 * iqr)

    @staticmethod
    def split(X, y, test_size=0.2, random_state=RANDOM_STATE,
              stratify=None):
        """Train/test split. Raises ValueError on empty inputs."""
        if len(X) == 0 or len(y) == 0:
            raise ValueError(
                "Cannot split an empty dataset into train/test sets.")
        return train_test_split(X, y, test_size=test_size,
                                random_state=random_state,
                                stratify=stratify)


# ---------------------------------------------------------------------------
# FeatureEngineer
# ---------------------------------------------------------------------------
class FeatureEngineer:
    """Feature scaling, encoding and creation of new features."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.encoders = {}

    def scale_features(self, X_train, X_test):
        """Standardise features (mean 0, standard deviation 1).

        The scaler is fitted on the training set only, so no information
        from the test set leaks into training.
        """
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)
        return X_train_s, X_test_s

    def encode_categorical(self, df, columns):
        """Label-encode the given text columns. Returns the encoded frame."""
        df = df.copy()
        for col in columns:
            enc = LabelEncoder()
            df[col] = enc.fit_transform(df[col].astype(str))
            self.encoders[col] = enc
        return df

    @staticmethod
    def add_features(df):
        """Create new features from existing ones (dataset aware).

        California Housing (sklearn feature names are averages):
        bedrooms as a fraction of rooms, rooms per occupant and
        income per occupant. Breast Cancer: mean area per unit of
        mean radius. Unknown columns are left untouched.
        """
        df = df.copy()
        if {"AveBedrms", "AveRooms"}.issubset(df.columns):
            df["bedrooms_ratio"] = df["AveBedrms"] / df["AveRooms"]
        if {"AveRooms", "AveOccup"}.issubset(df.columns):
            df["rooms_per_person"] = df["AveRooms"] / df["AveOccup"]
        if {"MedInc", "AveOccup"}.issubset(df.columns):
            df["income_per_occupant"] = df["MedInc"] / df["AveOccup"]
        if {"mean area", "mean radius"}.issubset(df.columns):
            df["area_per_radius"] = df["mean area"] / df["mean radius"]
        return df


# ---------------------------------------------------------------------------
# ModelTrainer
# ---------------------------------------------------------------------------
class ModelTrainer:
    """Train the machine learning models required by the OEL brief."""

    CLASSIFIERS = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100,
                                                random_state=RANDOM_STATE),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32),
                                              max_iter=500,
                                              random_state=RANDOM_STATE),
    }

    REGRESSORS = {
        "Linear Regression": LinearRegression(),
        "SVR": SVR(),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=100,
                                               random_state=RANDOM_STATE),
        "Neural Network (MLP)": MLPRegressor(hidden_layer_sizes=(64, 32),
                                             max_iter=500,
                                             random_state=RANDOM_STATE),
    }

    def __init__(self):
        self.models = {}

    def get_model(self, name, task):
        """Return a fresh model instance. Raises ValueError for bad names."""
        pool = (self.CLASSIFIERS if task == "classification"
                else self.REGRESSORS if task == "regression" else None)
        if pool is None:
            raise ValueError(
                "Unknown task %r. Use 'classification' or 'regression'."
                % task)
        if name not in pool:
            raise ValueError(
                "Unknown model %r for %s. Available models: %s"
                % (name, task, ", ".join(pool)))
        # Fresh copy so the same model is never trained twice by accident.
        from sklearn.base import clone
        return clone(pool[name])

    def train_all(self, X_train, y_train, task, names=None):
        """Train every model for the task and keep the fitted models.

        A model that fails is reported with a clear message and the
        remaining models still run (one failure does not stop the run).
        """
        pool = (self.CLASSIFIERS if task == "classification"
                else self.REGRESSORS)
        names = names or list(pool)
        trained = {}
        for name in names:
            try:
                model = self.get_model(name, task)
                model.fit(X_train, y_train)
                trained[name] = model
            except Exception as exc:
                print("WARNING: %s could not be trained: %s" % (name, exc))
        self.models.update(trained)
        return trained

    @staticmethod
    def predict(model, X):
        if model is None:
            raise ValueError("Cannot predict: no trained model was given.")
        return model.predict(X)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------
class Evaluator:
    """Evaluation metrics and model comparison."""

    @staticmethod
    def safe_divide(numerator, denominator):
        """Division that returns 0.0 instead of crashing on a zero divisor."""
        try:
            return numerator / denominator
        except ZeroDivisionError:
            return 0.0

    @staticmethod
    def evaluate_classification(y_true, y_pred, y_proba=None):
        """Accuracy, precision, recall, F1 and (if probabilities are given)
        ROC-AUC for a classifier. Raises ValueError on empty input."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if len(y_true) == 0:
            raise ValueError(
                "Cannot evaluate: no true labels were provided.")
        result = {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        }
        if y_proba is not None:
            try:
                result["ROC-AUC"] = roc_auc_score(y_true, y_proba)
            except ValueError:
                result["ROC-AUC"] = float("nan")
        return result

    @staticmethod
    def evaluate_regression(y_true, y_pred):
        """RMSE, MAE and R-squared for a regressor. Raises ValueError on
        empty input."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if len(y_true) == 0:
            raise ValueError(
                "Cannot evaluate: no true values were provided.")
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        return {
            "RMSE": rmse,
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred)),
        }

    @staticmethod
    def compare_classification(results):
        """Results dict -> DataFrame sorted by F1-Score (best first)."""
        df = pd.DataFrame(results).T
        return df.sort_values("F1-Score", ascending=False)

    @staticmethod
    def compare_regression(results):
        """Results dict -> DataFrame sorted by RMSE (best first)."""
        df = pd.DataFrame(results).T
        return df.sort_values("RMSE", ascending=True)


# ---------------------------------------------------------------------------
# Visualizer
# ---------------------------------------------------------------------------
class Visualizer:
    """Save the result plots as PNG files (also shown in the notebook)."""

    def __init__(self, out_dir="figures"):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def _save(self, fig, name):
        path = os.path.join(self.out_dir, name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_class_balance(self, y, name="class_balance.png"):
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = pd.Series(y).value_counts().sort_index()
        counts.plot(kind="bar", ax=ax, color=["#2e7d32", "#c62828"])
        ax.set_xlabel("Diagnosis (0 = benign, 1 = malignant)")
        ax.set_ylabel("Number of cases")
        ax.set_title("Class Balance - Breast Cancer Dataset")
        return self._save(fig, name)

    def plot_correlation_heatmap(self, df, columns, name="correlation.png"):
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df[columns].corr(), annot=True, fmt=".2f",
                    cmap="coolwarm", ax=ax)
        ax.set_title("Correlation Heatmap (selected features)")
        return self._save(fig, name)

    def plot_confusion_matrix(self, y_true, y_pred,
                              name="confusion_matrix.png"):
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Benign", "Malignant"],
                    yticklabels=["Benign", "Malignant"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title("Confusion Matrix - Best Classifier")
        return self._save(fig, name)

    def plot_roc_curves(self, roc_data, name="roc_curves.png"):
        """roc_data: {model name: (y_true, y_proba)}."""
        fig, ax = plt.subplots(figsize=(7, 5))
        for label, (y_true, y_proba) in roc_data.items():
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            auc = roc_auc_score(y_true, y_proba)
            ax.plot(fpr, tpr, label="%s (AUC = %.3f)" % (label, auc))
        ax.plot([0, 1], [0, 1], "k--", label="Random guess")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves - Classification Models")
        ax.legend(fontsize=8, loc="lower right")
        return self._save(fig, name)

    def plot_comparison_bars(self, df, metric, title,
                             name="comparison.png"):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        df_sorted = df.sort_values(metric, ascending=False)
        df_sorted[metric].plot(kind="bar", ax=ax, color="#1565c0")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
        for i, v in enumerate(df_sorted[metric]):
            ax.text(i, v, "%.3f" % v, ha="center", va="bottom", fontsize=8)
        return self._save(fig, name)

    def plot_actual_vs_predicted(self, y_true, y_pred,
                                 name="actual_vs_predicted.png"):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_true, y_pred, alpha=0.4, s=12, color="#1565c0")
        lo = min(min(y_true), min(y_pred))
        hi = max(max(y_true), max(y_pred))
        ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
        ax.set_xlabel("Actual median house value ($100,000s)")
        ax.set_ylabel("Predicted median house value ($100,000s)")
        ax.set_title("Actual vs Predicted - Best Regressor")
        ax.legend()
        return self._save(fig, name)

    def plot_feature_importance(self, model, feature_names, top_n=10,
                                name="feature_importance.png"):
        importances = model.feature_importances_
        idx = np.argsort(importances)[::-1][:top_n]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([feature_names[i] for i in idx][::-1],
                importances[idx][::-1], color="#2e7d32")
        ax.set_xlabel("Importance")
        ax.set_title("Top %d Important Features - Random Forest" % top_n)
        return self._save(fig, name)

    def plot_elbow(self, k_values, inertias, name="elbow.png"):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(k_values, inertias, marker="o")
        ax.set_xlabel("Number of clusters (K)")
        ax.set_ylabel("Inertia (within-cluster sum of squares)")
        ax.set_title("Elbow Method - Optimal K")
        return self._save(fig, name)

    def plot_clusters_pca(self, X_pca, labels, name="clusters_pca.png"):
        fig, ax = plt.subplots(figsize=(7, 5))
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels,
                             cmap="viridis", s=15, alpha=0.7)
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.set_title("K-Means Clusters visualised with PCA (2 components)")
        fig.colorbar(scatter, ax=ax, label="Cluster")
        return self._save(fig, name)

    def plot_workflow(self, name="workflow.png"):
        """Simple ML workflow diagram for the documentation."""
        fig, ax = plt.subplots(figsize=(9, 2.2))
        ax.axis("off")
        steps = ["Load CSV", "Preprocess\n+ EDA", "Feature\nEngineering",
                 "Train\nModels", "Evaluate\n+ Compare", "Predict\n(best model)"]
        for i, step in enumerate(steps):
            x = 0.03 + i * 0.163
            rect = plt.Rectangle((x, 0.25), 0.13, 0.5, facecolor="#e3f2fd",
                                 edgecolor="#1565c0", transform=ax.transAxes)
            ax.add_patch(rect)
            ax.text(x + 0.065, 0.5, step, ha="center", va="center",
                    transform=ax.transAxes, fontsize=9)
            if i < len(steps) - 1:
                ax.annotate("", xy=(x + 0.155, 0.5),
                            xytext=(x + 0.135, 0.5),
                            xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="->", color="#1565c0"))
        ax.set_title("Machine Learning Workflow of the System")
        return self._save(fig, name)


# ---------------------------------------------------------------------------
# MLPipeline
# ---------------------------------------------------------------------------
class MLPipeline:
    """End-to-end workflow: load -> preprocess -> engineer features ->
    train -> evaluate -> compare -> visualise. One object runs the whole
    system; each step is a separate method so it can be tested alone."""

    def __init__(self, classification_csv, regression_csv,
                 figures_dir="figures"):
        self.classification_csv = classification_csv
        self.regression_csv = regression_csv
        self.handler = DataHandler()
        self.engineer = FeatureEngineer()
        self.trainer = ModelTrainer()
        self.evaluator = Evaluator()
        self.visualizer = Visualizer(figures_dir)
        self.results = {}

    def run_classification(self, target="target", names=None):
        df = self.handler.load_csv(self.classification_csv)
        df = self.handler.handle_missing_values(df)
        df, _ = self.handler.remove_duplicates(df)
        df = self.engineer.add_features(df)
        X = df.drop(columns=[target])
        y = df[target]
        X_train, X_test, y_train, y_test = self.handler.split(
            X, y, test_size=0.2, stratify=y)
        X_train_s, X_test_s = self.engineer.scale_features(X_train, X_test)
        models = self.trainer.train_all(X_train_s, y_train,
                                        "classification", names)
        results, roc_data = {}, {}
        for name, model in models.items():
            y_pred = self.trainer.predict(model, X_test_s)
            y_proba = None
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test_s)[:, 1]
                roc_data[name] = (y_test, y_proba)
            results[name] = self.evaluator.evaluate_classification(
                y_test, y_pred, y_proba)
        table = self.evaluator.compare_classification(results)
        self.results["classification"] = table
        self.results["classification_models"] = models
        self.results["classification_test"] = (X_test_s, y_test)
        self.results["classification_features"] = list(X.columns)
        if roc_data:
            self.visualizer.plot_roc_curves(roc_data)
        return table

    def run_regression(self, target="MedHouseVal", names=None):
        df = self.handler.load_csv(self.regression_csv)
        df = self.handler.handle_missing_values(df)
        df, _ = self.handler.remove_duplicates(df)
        df = self.engineer.add_features(df)
        X = df.drop(columns=[target])
        y = df[target]
        X_train, X_test, y_train, y_test = self.handler.split(X, y)
        X_train_s, X_test_s = self.engineer.scale_features(X_train, X_test)
        models = self.trainer.train_all(X_train_s, y_train,
                                        "regression", names)
        results = {}
        for name, model in models.items():
            y_pred = self.trainer.predict(model, X_test_s)
            results[name] = self.evaluator.evaluate_regression(y_test, y_pred)
        table = self.evaluator.compare_regression(results)
        self.results["regression"] = table
        self.results["regression_models"] = models
        self.results["regression_test"] = (X_test_s, y_test)
        self.results["regression_features"] = list(X.columns)
        return table

    def run_clustering(self, target="target", k_range=range(1, 11),
                       n_clusters=2):
        """K-Means on the classification data + PCA to 2 components."""
        df = self.handler.load_csv(self.classification_csv)
        df = self.handler.handle_missing_values(df)
        X = df.drop(columns=[target])
        X_scaled = StandardScaler().fit_transform(X)
        inertias = []
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=10,
                        random_state=RANDOM_STATE)
            km.fit(X_scaled)
            inertias.append(km.inertia_)
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        X_pca = pca.fit_transform(X_scaled)
        km = KMeans(n_clusters=n_clusters, n_init=10,
                    random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        silhouette = silhouette_score(X_scaled, labels)
        self.visualizer.plot_elbow(list(k_range), inertias)
        self.visualizer.plot_clusters_pca(X_pca, labels)
        self.results["clustering"] = {
            "k_range": list(k_range),
            "inertias": inertias,
            "explained_variance_ratio": list(
                pca.explained_variance_ratio_),
            "silhouette_score": float(silhouette),
            "n_clusters": n_clusters,
            "cluster_sizes": pd.Series(labels).value_counts().to_dict(),
        }
        return self.results["clustering"]

    def run_all(self):
        self.run_classification()
        self.run_regression()
        self.run_clustering()
        return self.results
