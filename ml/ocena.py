import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

KATALOG_ML = Path(__file__).parent
SEED = 42
N_RESAMPLES = 1000

CECHY_SYMB = ["klimat", "mechanika", "walka"]
CECHY_LICZB = ["sredni_wiek"]
CECHY_X = CECHY_SYMB + CECHY_LICZB
CEL = "system"


def policz_metryki(y_true, y_pred, y_proba, klasy):
    missing_reasons = {}
    if len(set(y_true)) == len(klasy):
        roc_auc = float(
            roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=klasy)
        )
    else:
        roc_auc = None
        missing_reasons["roc_auc_ovr_macro"] = (
            "Brak wszystkich klas w zbiorze testowym — nie można policzyć AUC macro OvR."
        )

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", labels=klasy, zero_division=0)), 4
        ),
        "roc_auc_ovr_macro": None if roc_auc is None else round(roc_auc, 4),
    }, missing_reasons


def raport_per_class(y_true, y_pred, klasy):
    rep = classification_report(
        y_true, y_pred, labels=klasy, output_dict=True, zero_division=0
    )
    wynik = []
    for k in klasy:
        r = rep[k]
        wynik.append({
            "class": k,
            "precision": round(float(r["precision"]), 4),
            "recall": round(float(r["recall"]), 4),
            "f1": round(float(r["f1-score"]), 4),
            "support": int(r["support"]),
        })
    return wynik


def main():
    df = pd.read_csv(KATALOG_ML / "dane.csv")
    podzial = json.loads((KATALOG_ML / "podzial.json").read_text(encoding="utf-8"))

    df_train = df[df["sample_id"].isin(podzial["train_sample_ids"])].reset_index(drop=True)
    df_test = df[df["sample_id"].isin(podzial["test_sample_ids"])].reset_index(drop=True)

    X_train, y_train = df_train[CECHY_X], df_train[CEL]
    X_test, y_test = df_test[CECHY_X], df_test[CEL].to_numpy()

    # 1. Wczytanie zamrożonego modelu z Z5 (bez ponownego strojenia!)
    drzewo = joblib.load(KATALOG_ML / "model.joblib")
    klasy = list(drzewo.classes_)

    # 2. Model bazowy (najczęstsza klasa z treningu)
    bazowy = DummyClassifier(strategy="most_frequent")
    bazowy.fit(X_train, y_train)

    # 3. Predykcje na odłożonym zbiorze testowym (jedna końcowa ocena)
    pred_tree = drzewo.predict(X_test)
    proba_tree = drzewo.predict_proba(X_test)
    pred_dummy = bazowy.predict(X_test)
    proba_dummy = bazowy.predict_proba(X_test)

    # Zapis predykcji testowych
    pd.DataFrame({
        "sample_id": df_test["sample_id"],
        "y_true": y_test,
        "pred_drzewo": pred_tree,
        "pred_dummy": pred_dummy,
    }).to_csv(KATALOG_ML / "predykcje_test.csv", index=False, encoding="utf-8")

    # 4. Metryki punktowe, per_class i macierze pomyłek
    m_tree, miss_tree = policz_metryki(y_test, pred_tree, proba_tree, klasy)
    m_dummy, miss_dummy = policz_metryki(y_test, pred_dummy, proba_dummy, klasy)

    cm_tree = confusion_matrix(y_test, pred_tree, labels=klasy).tolist()
    cm_dummy = confusion_matrix(y_test, pred_dummy, labels=klasy).tolist()

    # 5. Bootstrap percentylowy (1000 prób) — osobno i sparowana różnica
    rng = np.random.default_rng(SEED)
    n = len(y_test)
    boot_tree, boot_dummy, boot_diff = [], [], []

    for _ in range(N_RESAMPLES):
        idx = rng.integers(0, n, n)
        ft = f1_score(y_test[idx], pred_tree[idx], average="macro", labels=klasy, zero_division=0)
        fd = f1_score(y_test[idx], pred_dummy[idx], average="macro", labels=klasy, zero_division=0)
        boot_tree.append(ft)
        boot_dummy.append(fd)
        boot_diff.append(ft - fd)

    ci_tree = [round(float(x), 4) for x in np.percentile(boot_tree, [2.5, 97.5])]
    ci_dummy = [round(float(x), 4) for x in np.percentile(boot_dummy, [2.5, 97.5])]
    ci_diff = [round(float(x), 4) for x in np.percentile(boot_diff, [2.5, 97.5])]
    diff_point = round(m_tree["f1_macro"] - m_dummy["f1_macro"], 4)

    # 6. Dokładny test McNemara (drzewo vs dummy)
    ok_a = pred_tree == y_test
    ok_b = pred_dummy == y_test
    b = int((ok_a & ~ok_b).sum())
    c = int((~ok_a & ok_b).sum())
    p_value = 1.0 if (b + c == 0) else float(binomtest(b, b + c, p=0.5).pvalue)

    # 7. Wykres rozkładu bootstrap macro-F1 drzewa
    plt.figure(figsize=(7.5, 4.2))
    plt.hist(boot_tree, bins=20, edgecolor="white", alpha=0.85)
    plt.axvline(m_tree["f1_macro"], color="red", linestyle="-", lw=2, label=f"punktowo: {m_tree['f1_macro']:.4f}")
    plt.axvline(ci_tree[0], color="black", linestyle="--", lw=1.5, label=f"95% CI: [{ci_tree[0]:.4f}, {ci_tree[1]:.4f}]")
    plt.axvline(ci_tree[1], color="black", linestyle="--", lw=1.5)
    plt.xlabel("macro-F1 (próby bootstrap)")
    plt.ylabel("Liczba prób")
    plt.title(f"Rozkład bootstrap macro-F1 drzewa na teście (n={n}, {N_RESAMPLES} losowań)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "bootstrap_f1.png", dpi=180)
    plt.close()

    # 8. Zapis kontraktu ml/results.json
    results = {
        "schema_version": "1.0",
        "project": "system_doradczy_rpg",
        "label_source": "rule_engine",
        "limitations": [
            "Etykiety pochodzą z własnego silnika regułowego (rule_engine), więc wyniki mierzą wyłącznie zdolność odtwarzania zapisanych reguł, a nie trafność merytoryczną rekomendacji RPG.",
            "Zbiór testowy zawiera klasy o małej liczebności (np. DnD_5e: support=2, Lasers_and_Feelings: support=4), co zwiększa szerokość przedziału ufności macro-F1.",
            "Przypadki spoza pokrycia reguł (16 luk dla sredni_wiek w {10, 11}) zostały wykluczone przed podziałem i nie są oceniane przez model."
        ],
        "split": {
            "method": podzial["metoda"],
            "seed": podzial["random_state"],
            "test_size": round(len(df_test) / len(df), 4),
            "grouped": True,
            "stratified": True,
            "split_file": "ml/podzial.json",
            "n_train": int(len(df_train)),
            "n_test": int(len(df_test)),
        },
        "classes": klasy,
        "models": [
            {
                "name": "drzewo",
                "evaluation_set": "test",
                "metrics": m_tree,
                "missing_reasons": miss_tree,
                "per_class": raport_per_class(y_test, pred_tree, klasy),
                "confusion_matrix": cm_tree,
                "confidence_intervals": {
                    "f1_macro": {
                        "low": ci_tree[0],
                        "high": ci_tree[1],
                        "level": 0.95,
                        "n_resamples": N_RESAMPLES,
                        "seed": SEED,
                    }
                },
            },
            {
                "name": "dummy",
                "evaluation_set": "test",
                "metrics": m_dummy,
                "missing_reasons": miss_dummy,
                "per_class": raport_per_class(y_test, pred_dummy, klasy),
                "confusion_matrix": cm_dummy,
                "confidence_intervals": {
                    "f1_macro": {
                        "low": ci_dummy[0],
                        "high": ci_dummy[1],
                        "level": 0.95,
                        "n_resamples": N_RESAMPLES,
                        "seed": SEED,
                    }
                },
            },
        ],
        "comparisons": [
            {
                "model_a": "drzewo",
                "model_b": "dummy",
                "metric": "f1_macro",
                "difference": diff_point,
                "confidence_interval": {
                    "low": ci_diff[0],
                    "high": ci_diff[1],
                    "level": 0.95,
                    "n_resamples": N_RESAMPLES,
                    "seed": SEED,
                },
                "test": {
                    "name": "exact_mcnemar",
                    "b": b,
                    "c": c,
                    "p_value": p_value,
                },
            }
        ],
    }

    (KATALOG_ML / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=== Końcowa ocena na teście (n =", n, ") ===")
    print("Drzewo:", m_tree, "| 95% CI macro-F1:", ci_tree)
    print("Dummy: ", m_dummy, "| 95% CI macro-F1:", ci_dummy)
    print(f"Różnica macro-F1 (drzewo - dummy): {diff_point:+.4f} | 95% CI: {ci_diff}")
    print(f"Exact McNemar: b={b}, c={c}, p={p_value:.3e}")
    print("\nZapisano: ml/results.json, ml/predykcje_test.csv, ml/bootstrap_f1.png")


if __name__ == "__main__":
    main()