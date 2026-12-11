import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
TARGET = "Class"

def make_models(y):
    ratio = (y == 0).sum() / max((y == 1).sum(), 1)
    lr = Pipeline([("scale", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced",
         max_iter=2000, solver="liblinear", random_state=SEED))])
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
        class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    xgb = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, objective="binary:logistic",
        eval_metric="aucpr", scale_pos_weight=ratio, tree_method="hist",
        n_jobs=-1, random_state=SEED)
    voting = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("xgb", xgb)],
        voting="soft", weights=[1, 1, 2], n_jobs=-1)
    return {"Logistic Regression": lr, "Random Forest": rf,
            "XGBoost": xgb, "Combined Soft Voting": voting}

def best_threshold(y, prob):
    ts = np.linspace(0.05, 0.95, 181)
    return float(max(ts, key=lambda t: f1_score(y, prob >= t, zero_division=0)))

def evaluate(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {"threshold": threshold,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1_score": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "confusion_matrix": confusion_matrix(y, pred).tolist()}

def train(path, output):
    df = pd.read_csv(path).replace([np.inf, -np.inf], np.nan).dropna()
    if TARGET not in df: raise ValueError("Dataset needs a 'Class' target column (0=legitimate, 1=fraud).")
    y, X = df[TARGET].astype(int), df.drop(columns=[TARGET, "id"], errors="ignore")
    if set(y.unique()) != {0, 1}: raise ValueError("'Class' must contain both 0 and 1.")
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=.30, stratify=y, random_state=SEED)
    Xv, Xte, yv, yte = train_test_split(Xtmp, ytmp, test_size=.50, stratify=ytmp, random_state=SEED)
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, model in make_models(ytr).items():
        print("Training", name)
        model.fit(Xtr, ytr)
        threshold = best_threshold(yv, model.predict_proba(Xv)[:, 1])
        prob = model.predict_proba(Xte)[:, 1]
        results[name] = evaluate(yte, prob, threshold)
        filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump({"model": model, "threshold": threshold, "features": list(X.columns)}, out / filename)
    table = pd.DataFrame(results).T.sort_values("pr_auc", ascending=False)
    table.to_csv(out / "model_comparison.csv", index_label="model")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print("\nTEST RESULTS (ranked by PR-AUC)")
    print(table[["threshold","precision","recall","f1_score","roc_auc","pr_auc"]].to_string())
    print("\nSaved models and reports in", out.resolve())

def predict(model_path, data_path, output):
    bundle = joblib.load(model_path); data = pd.read_csv(data_path)
    features = bundle["features"]; missing = set(features) - set(data.columns)
    if missing: raise ValueError(f"Missing feature columns: {sorted(missing)}")
    prob = bundle["model"].predict_proba(data[features])[:, 1]
    data["fraud_probability"] = prob
    data["prediction"] = (prob >= bundle["threshold"]).astype(int)
    data["risk"] = np.where(data["prediction"] == 1, "REVIEW", "LOW")
    data.to_csv(output, index=False); print("Predictions saved to", output)


'''def predict_all(data_path, output="all_model_predictions.csv",
                model_dir="artifacts"):

    data = pd.read_csv(data_path)

    model_files = {
        "Logistic_Regression": "logistic_regression.joblib",
        "Random_Forest": "random_forest.joblib",
        "XGBoost": "xgboost.joblib",
        "Combined_Model": "combined_soft_voting.joblib"
    }

    results = data.copy()

    for name, filename in model_files.items():
        bundle = joblib.load(Path(model_dir) / filename)

        model = bundle["model"]
        threshold = bundle["threshold"]
        features = bundle["features"]

        probabilities = model.predict_proba(data[features])[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        results[f"{name}_Probability"] = probabilities
        results[f"{name}_Prediction"] = predictions

    results.to_csv(output, index=False)

    print("Predictions generated successfully!")
    print(f"Output saved to: {output}")'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train"); a.add_argument("--data", required=True); a.add_argument("--output", default="artifacts")
    b = sub.add_parser("predict"); b.add_argument("--model", required=True); b.add_argument("--data", required=True); b.add_argument("--output", default="predictions.csv")
    #c = sub.add_parser("predict-all"); c.add_argument("--data", required=True); c.add_argument("--output", default="all_model_predictions.csv"); c.add_argument("--model-dir", default="artifacts")
    args = parser.parse_args()

    if args.cmd == "train":
        train(args.data, args.output)

    elif args.cmd == "predict":
        predict(args.model, args.data, args.output)

    #elif args.cmd == "predict-all":
    #    predict_all(args.data, args.output, args.model_dir)
