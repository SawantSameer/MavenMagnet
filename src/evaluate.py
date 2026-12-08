import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, classification_report
from sklearn.preprocessing import MultiLabelBinarizer

SEP = " > "

def to_level1(labels):
    return sorted({l.split(SEP)[0] for l in labels})

def _score(y_true, y_pred, classes):
    mlb = MultiLabelBinarizer(classes=classes)
    T, P = mlb.fit_transform(y_true), mlb.transform(y_pred)
    out = {}
    p, r, f, _ = precision_recall_fscore_support(T, P, average="micro", zero_division=0)
    out.update(micro_p=p, micro_r=r, micro_f1=f)
    present = np.where(T.sum(0) > 0)[0]          # macro only over labels in y_true
    p, r, f, _ = precision_recall_fscore_support(T, P, average="macro",
                                                 labels=present, zero_division=0)
    out.update(macro_p=p, macro_r=r, macro_f1=f)
    out["exact_match"] = (T == P).all(axis=1).mean()
    return out

def evaluate(y_true, y_pred, classes):
    l1_classes = sorted({c.split(SEP)[0] for c in classes})
    return pd.DataFrame({
        "L1 > L2": _score(y_true, y_pred, classes),
        "Level 1": _score([to_level1(x) for x in y_true],
                          [to_level1(x) for x in y_pred], l1_classes),
    }).round(3)

def per_label(y_true, y_pred, classes):
    mlb = MultiLabelBinarizer(classes=classes)
    T, P = mlb.fit_transform(y_true), mlb.transform(y_pred)
    rep = classification_report(T, P, target_names=classes,
                                zero_division=0, output_dict=True)
    return (pd.DataFrame(rep).T.loc[classes]
              .query("support > 0").sort_values("f1-score"))