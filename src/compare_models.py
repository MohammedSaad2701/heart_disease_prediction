"""Compare 12 scikit-learn classifiers and a tuned LightGBM on the heart disease data.

Usage:
    python src/compare_models.py --data data/heart.csv
"""
import argparse

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, NuSVC
from sklearn.tree import DecisionTreeClassifier

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Nearest Neighbors": KNeighborsClassifier(),
    "Support Vectors": SVC(probability=True),
    "Nu SVC": NuSVC(probability=True),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "Naive Bayes": GaussianNB(),
    "Linear DA": LinearDiscriminantAnalysis(),
    "Quadratic DA": QuadraticDiscriminantAnalysis(),
    "Neural Net": MLPClassifier(max_iter=1000),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/heart.csv")
    args = p.parse_args()

    df = pd.read_csv(args.data)
    X, y = df.drop(columns="target"), df["target"]
    X_scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    rows = []
    for name, model in MODELS.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        rows.append({"Classifier": name,
                     "Accuracy": round(100 * accuracy_score(y_test, pred), 2),
                     "ROC_AUC": round(roc_auc_score(y_test, prob), 3),
                     "Recall": round(recall_score(y_test, pred), 3),
                     "Precision": round(precision_score(y_test, pred), 3),
                     "F1": round(f1_score(y_test, pred), 3)})
    print(pd.DataFrame(rows).sort_values("Accuracy", ascending=False).to_string(index=False))

    # tuned LightGBM (unscaled features, same split)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    grid = GridSearchCV(LGBMClassifier(random_state=0, verbose=-1),
                        {"num_leaves": [20, 100], "max_depth": [5, 15], "min_data_in_leaf": [80, 120]}, cv=5)
    grid.fit(Xtr, ytr)
    print("\nBest LightGBM params:", grid.best_params_)
    lgbm = LGBMClassifier(**grid.best_params_, verbose=-1).fit(Xtr, ytr)
    print(classification_report(yte, lgbm.predict(Xte)))


if __name__ == "__main__":
    np.random.seed(0)
    main()