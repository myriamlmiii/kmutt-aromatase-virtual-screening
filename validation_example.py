"""Teaching example with generated numeric data and fictional group IDs only."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(x, labels, groups):
    """Each group must stay wholly on one side of each fold boundary."""
    if np.any(np.asarray(groups) == ""):
        raise ValueError("missing group")
    folds = []
    importance = []
    for i, (train, test) in enumerate(GroupKFold(n_splits=5).split(x,labels,groups)):
        overlap = set(groups[train]).intersection(groups[test])
        if overlap:
            raise ValueError("group leakage")
        if min(len(np.unique(labels[part])) for part in [train,test]) < 2:
            raise ValueError("each partition requires both classes")
        estimator = make_pipeline(StandardScaler(),LogisticRegression())
        estimator.fit(x[train],labels[train])
        prediction = estimator.predict_proba(x[test])[:,1]
        folds.append({"fold":i+1, "test_size":len(test), "group_overlap":len(overlap),
                      "roc_auc":round(float(roc_auc_score(labels[test],prediction)),4)})
        result = permutation_importance(estimator,x[test],labels[test],
                                        scoring="roc_auc",n_repeats=10,random_state=i)
        importance.append(result.importances_mean)
    return folds, np.array(importance)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(50),10)
    x = rng.normal(size=(len(groups),5))
    x[:,1] += rng.normal(size=50)[groups]
    labels = (x[:,0] - .55*x[:,1] + rng.normal(size=len(groups)) > 0).astype(int)
    folds, values = evaluate(x,labels,groups)
    Path("synthetic_folds.json").write_text(json.dumps(
        {"synthetic":True, "folds":folds},indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(8,3.5),layout="constrained")
    ax.barh(["X1","X2","X3","X4","X5"],values.mean(axis=0),
            xerr=values.std(axis=0),color="#535bd5",capsize=4)
    ax.set_title("Synthetic example only · five group-disjoint folds",loc="left",weight="bold")
    ax.set_xlabel("Drop in ROC AUC after shuffling a feature (mean ± fold SD)")
    ax.spines[["right","top"]].set_visible(False)
    ax.axvline(0,color="#14192b",linewidth=1)
    fig.savefig("synthetic_importance.png",dpi=130)
