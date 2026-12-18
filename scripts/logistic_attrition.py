import argparse
import io
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "HR-Employees-cleaning.csv"
STRATEGIES = ["baseline", "class_weight", "smotenc"]  # du plus simple au plus complexe
PARAM_GRID = {
    "clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
    "clf__l1_ratio": [0.0, 0.5, 1.0],
}


# --------------------------------------------------------------------------- #
# 1. Chargement complet + nettoyage
# --------------------------------------------------------------------------- #
def read_full_csv(path: Path, side: str = "all") -> pd.DataFrame:
    """Charge TOUTES les lignes (aucun head/nrows). En cas de conflit git,
    side='all' garde les deux versions, 'head' / 'theirs' une seule."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not any(l.startswith("<<<<<<<") for l in lines):
        df = pd.read_csv(path)
        print(f"[info] fichier chargé en entier : {len(df)} lignes")
        return df

    sections = {"outside": [], "head": [], "theirs": []}
    state = "outside"
    for l in lines:
        if l.startswith("<<<<<<<"):
            state = "head"
        elif l.startswith("=======") and state == "head":
            state = "theirs"
        elif l.startswith(">>>>>>>"):
            state = "outside"
        else:
            sections[state].append(l)

    header = next(l for l in lines if l.startswith("Age,"))
    wanted = ["outside", "head", "theirs"] if side == "all" else ["outside", side]
    frames = []
    for name in wanted:
        body = [l for l in sections[name] if l.strip() and l != header]
        if body:
            frames.append(pd.read_csv(io.StringIO("\n".join([header] + body))))
            print(f"[info] bloc '{name}' : {len(frames[-1])} lignes")
    df = pd.concat(frames, ignore_index=True)
    print(f"[info] conflit git détecté -> version '{side}' | total : {len(df)} lignes")
    return df


def prepare(df: pd.DataFrame):
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[info] lignes identiques supprimées : {n0 - len(df)} | lignes : {len(df)}")

    y = (df["Attrition"].astype(str).str.strip().str.lower() == "yes").astype(int)
    groups = df["EmployeeNumber"]

    today = pd.Timestamp.today().normalize()
    hire = pd.to_datetime(df["HireDate"], errors="coerce")
    promo = pd.to_datetime(df["LastPromotionDate"], errors="coerce")
    promo = promo.where(promo <= today)  # dates futures incohérentes -> NaN
    df["HireYear"] = hire.dt.year
    df["PromoYear"] = promo.dt.year
    df["PromoMissing"] = promo.isna().astype(int)

    df["TenureRatio"] = df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1)
    df["IncomePerLevel"] = df["MonthlyIncome"] / df["JobLevel"]
    df["IncomePerYearWorked"] = df["MonthlyIncome"] / (df["TotalWorkingYears"] + 1)
    df["PromoGap"] = df["YearsAtCompany"] - df["YearsSinceLastPromotion"]
    df["SatisfactionMean"] = df[
        ["EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]
    ].mean(axis=1)

    drop = ["Attrition", "EmployeeNumber", "HireDate", "LastPromotionDate", "YearsToRetire"]
    X = df.drop(columns=drop)
    X = X.loc[:, X.nunique(dropna=False) > 1]
    return X, y, groups


# --------------------------------------------------------------------------- #
# 2. Pipeline commun aux 3 stratégies
# --------------------------------------------------------------------------- #
def build_pipeline(strategy: str, num_cols: list, cat_cols: list) -> Pipeline:
    n_num, n_cat = len(num_cols), len(cat_cols)

    # Étape 1 : imputation + encodage ordinal (format attendu par SMOTENC)
    prep1 = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    # Étape 2 : standardisation + one-hot (après le rééchantillonnage éventuel)
    prep2 = ColumnTransformer(
        [
            ("num", StandardScaler(), list(range(n_num))),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(range(n_num, n_num + n_cat))),
        ]
    )
    clf = LogisticRegression(
        solver="saga",
        penalty="elasticnet",
        class_weight="balanced" if strategy == "class_weight" else None,
        max_iter=10000,
        random_state=SEED,
    )

    steps = [("prep1", prep1)]
    if strategy == "smotenc":
        steps.append(
            (
                "smote",
                SMOTENC(
                    categorical_features=list(range(n_num, n_num + n_cat)),
                    sampling_strategy="auto",
                    k_neighbors=5,
                    random_state=SEED,
                ),
            )
        )
    steps += [("prep2", prep2), ("clf", clf)]
    return Pipeline(steps)


def best_f1_threshold(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.argmax(f1[:-1]))
    return float(f1[i]), float(thr[i])


def feature_names(model: Pipeline, num_cols, cat_cols):
    """Reconstruit les noms lisibles des colonnes vues par la régression."""
    ordenc = model.named_steps["prep1"].named_transformers_["cat"]
    ohe = model.named_steps["prep2"].named_transformers_["cat"]
    names = list(num_cols)
    for col, codes, original in zip(cat_cols, ohe.categories_, ordenc.categories_):
        for code in codes:
            c = int(code)
            names.append(f"{col}={original[c]}" if c >= 0 else f"{col}=inconnu")
    return names


# --------------------------------------------------------------------------- #
# 3. Programme principal
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    ap.add_argument("--side", choices=["all", "head", "theirs"], default="all")
    ap.add_argument("--repeats", type=int, default=3, help="répétitions de la CV 5 plis")
    ap.add_argument("--out", default="logreg_attrition2.joblib")
    args = ap.parse_args()

    df = read_full_csv(Path(args.data), args.side)
    X, y, groups = prepare(df)
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    X = X[num_cols + cat_cols]  # ordre cohérent avec le pipeline
    print(f"[info] X : {X.shape} | positifs : {y.mean():.1%}")

    # Split 80/20 stratifié ET groupé par employé (le test n'est utilisé qu'à la fin)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, te = next(splitter.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    g_tr = groups.iloc[tr]
    print(f"[info] train : {len(X_tr)} ({y_tr.mean():.1%} pos.) | test : {len(X_te)} ({y_te.mean():.1%} pos.)")

    results, best_models, thresholds = {}, {}, {}
    tune_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)

    for strat in STRATEGIES:
        print(f"\n--- Stratégie : {strat} ---")
        grid = GridSearchCV(
            build_pipeline(strat, num_cols, cat_cols),
            PARAM_GRID,
            scoring="average_precision",
            cv=tune_cv,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_tr, y_tr, groups=g_tr)
        print(f"  meilleurs paramètres : {grid.best_params_}")
        best_models[strat] = grid.best_estimator_

        # Évaluation par CV répétée (prédictions out-of-fold)
        pr, roc, f1, thr = [], [], [], []
        for r in range(args.repeats):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 100 + r)
            oof = cross_val_predict(
                grid.best_estimator_, X_tr, y_tr, cv=cv, groups=g_tr, method="predict_proba", n_jobs=-1
            )[:, 1]
            pr.append(average_precision_score(y_tr, oof))
            roc.append(roc_auc_score(y_tr, oof))
            f, t = best_f1_threshold(y_tr, oof)
            f1.append(f)
            thr.append(t)
        results[strat] = {
            "PR-AUC": (np.mean(pr), np.std(pr)),
            "ROC-AUC": (np.mean(roc), np.std(roc)),
            "F1": (np.mean(f1), np.std(f1)),
            "Seuil": np.mean(thr),
        }
        thresholds[strat] = float(np.mean(thr))

    # ----------------------------- Tableau comparatif ----------------------------- #
    table = pd.DataFrame(
        {
            s: {
                "PR-AUC": f"{r['PR-AUC'][0]:.3f} ± {r['PR-AUC'][1]:.3f}",
                "ROC-AUC": f"{r['ROC-AUC'][0]:.3f} ± {r['ROC-AUC'][1]:.3f}",
                "F1 (seuil opt.)": f"{r['F1'][0]:.3f} ± {r['F1'][1]:.3f}",
                "Seuil moyen": f"{r['Seuil']:.3f}",
            }
            for s, r in results.items()
        }
    ).T
    print(f"\n=========== COMPARAISON (CV {args.repeats}x5 plis, train uniquement) ===========")
    print(table.to_string())

    # ----------------------------- Choix de la meilleure ----------------------------- #
    top = max(STRATEGIES, key=lambda s: results[s]["PR-AUC"][0])
    top_mean, top_std = results[top]["PR-AUC"]
    winner = top
    for s in STRATEGIES:  # du plus simple au plus complexe
        if results[s]["PR-AUC"][0] >= top_mean - max(top_std, 1e-9):
            winner = s
            break
    if winner != top:
        print(f"\n[choix] '{top}' a le meilleur PR-AUC, mais '{winner}' est dans son écart-type "
              f"-> on retient la stratégie la plus simple : {winner}")
    else:
        print(f"\n[choix] stratégie retenue : {winner}")

    # ----------------------------- Évaluation finale sur le test ----------------------------- #
    final = best_models[winner]  # déjà réentraîné sur tout le train (refit=True)
    threshold = thresholds[winner]
    proba = final.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)

    print(f"\n================ RÉSULTATS TEST — {winner} ================")
    print(f"ROC-AUC : {roc_auc_score(y_te, proba):.4f}")
    print(f"PR-AUC  : {average_precision_score(y_te, proba):.4f}  (baseline = {y_te.mean():.3f})")
    print(f"F1      : {f1_score(y_te, pred):.4f}  (seuil = {threshold:.3f})")
    print("\nMatrice de confusion [[TN FP] [FN TP]] :")
    print(confusion_matrix(y_te, pred))
    print("\n", classification_report(y_te, pred, target_names=["Reste", "Part"], digits=3))

    # Interprétation : odds ratios (variables numériques standardisées -> par écart-type)
    names = feature_names(final, num_cols, cat_cols)
    coef = pd.Series(final.named_steps["clf"].coef_[0], index=names)
    odds = np.exp(coef).sort_values(ascending=False)
    print("Facteurs qui AUGMENTENT le risque de départ (odds ratio > 1) :")
    print(odds.head(10).round(3).to_string())
    print("\nFacteurs qui DIMINUENT le risque de départ (odds ratio < 1) :")
    print(odds.tail(10).round(3).to_string())

    joblib.dump(
        {"model": final, "strategy": winner, "threshold": threshold, "features": X.columns.tolist()},
        args.out,
    )
    print(f"\n[ok] modèle sauvegardé -> {args.out}")


if __name__ == "__main__":
    main()
