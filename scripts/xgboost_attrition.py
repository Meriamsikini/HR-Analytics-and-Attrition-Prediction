import argparse
import io
import warnings
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "HR-Employees-cleaning.csv"
STRATEGIES = ["baseline", "scale_pos_weight", "smotenc"]  # du plus simple au plus complexe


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
def build_pipeline(strategy: str, num_cols: list, cat_cols: list, params: dict) -> Pipeline:
    n_num, n_cat = len(num_cols), len(cat_cols)

    # Étape 1 : imputation + encodage ordinal (format attendu par SMOTENC, sans NaN)
    prep1 = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    # Étape 2 : one-hot des catégories (après le rééchantillonnage éventuel)
    prep2 = ColumnTransformer(
        [
            ("num", "passthrough", list(range(n_num))),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(range(n_num, n_num + n_cat))),
        ]
    )
    clf = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
        **params,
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


def tune(strategy, X_tr, y_tr, splits, num_cols, cat_cols, n_trials, ratio) -> dict:
    """Optuna : même espace et même graine pour les 3 stratégies.
    Seule 'scale_pos_weight' optimise aussi ce paramètre."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
        }
        if strategy == "scale_pos_weight":
            params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, ratio * 1.5)

        scores = []
        for tr_i, va_i in splits:
            pipe = build_pipeline(strategy, num_cols, cat_cols, params)
            pipe.fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
            p = pipe.predict_proba(X_tr.iloc[va_i])[:, 1]
            scores.append(average_precision_score(y_tr.iloc[va_i], p))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"  PR-AUC (tuning CV) : {study.best_value:.4f}")
    return study.best_params


def best_f1_threshold(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.argmax(f1[:-1]))
    return float(f1[i]), float(thr[i])


def feature_names(model: Pipeline, num_cols, cat_cols):
    """Reconstruit les noms lisibles des colonnes vues par XGBoost."""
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
    ap.add_argument("--trials", type=int, default=30, help="essais Optuna PAR stratégie")
    ap.add_argument("--repeats", type=int, default=3, help="répétitions de la CV 5 plis")
    ap.add_argument("--out", default="xgb_attrition2.joblib")
    args = ap.parse_args()

    df = read_full_csv(Path(args.data), args.side)
    X, y, groups = prepare(df)
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    X = X[num_cols + cat_cols]
    print(f"[info] X : {X.shape} | positifs : {y.mean():.1%}")

    # Split 80/20 stratifié ET groupé par employé (le test n'est utilisé qu'à la fin)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, te = next(splitter.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    g_tr = groups.iloc[tr]
    ratio = (y_tr == 0).sum() / (y_tr == 1).sum()
    print(f"[info] train : {len(X_tr)} ({y_tr.mean():.1%} pos.) | test : {len(X_te)} ({y_te.mean():.1%} pos.)")
    print(f"[info] ratio majoritaire/minoritaire (train) : {ratio:.2f}")

    # Mêmes plis de tuning pour toutes les stratégies
    tune_splits = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1).split(X_tr, y_tr, g_tr)
    )

    results, best_params, thresholds = {}, {}, {}
    for strat in STRATEGIES:
        print(f"\n--- Stratégie : {strat} ({args.trials} essais Optuna) ---")
        params = tune(strat, X_tr, y_tr, tune_splits, num_cols, cat_cols, args.trials, ratio)
        best_params[strat] = params
        print(f"  meilleurs paramètres : {params}")

        # Évaluation par CV répétée (prédictions out-of-fold)
        pr, roc, f1, thr = [], [], [], []
        for r in range(args.repeats):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 100 + r)
            oof = cross_val_predict(
                build_pipeline(strat, num_cols, cat_cols, params),
                X_tr, y_tr, cv=cv, groups=g_tr, method="predict_proba",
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

    # ----------------------------- Réentraînement + test ----------------------------- #
    final = build_pipeline(winner, num_cols, cat_cols, best_params[winner])
    final.fit(X_tr, y_tr)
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

    names = feature_names(final, num_cols, cat_cols)
    imp = pd.Series(final.named_steps["clf"].feature_importances_, index=names)
    print("Top 15 features (importance XGBoost) :")
    print(imp.sort_values(ascending=False).head(15).round(4).to_string())

    joblib.dump(
        {
            "model": final,
            "strategy": winner,
            "params": best_params[winner],
            "threshold": threshold,
            "features": X.columns.tolist(),
        },
        args.out,
    )
    print(f"\n[ok] modèle sauvegardé -> {args.out}")


if __name__ == "__main__":
    main()
