"""전통적인 ML 모델과 전처리를 같은 조건으로 비교한다. GPU는 필요 없다.

    python compare_ml.py models       SVM, 랜덤 포레스트, XGBoost 학습 (몇 분 걸린다)
    python compare_ml.py preprocess   전처리 비교
    python compare_ml.py words        로지스틱 회귀가 크게 본 단어
"""

import argparse
from collections import Counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import preprocess
from data import LABELS, ROOT, load_labels, split_by_document, write_jsonl
from train_tfidf import build_model

MODELS = {
    # 로지스틱 회귀는 train_tfidf.py에서 학습한다.
    "svm": LinearSVC(class_weight="balanced", random_state=42),
    "random_forest": RandomForestClassifier(300, class_weight="balanced", random_state=42, n_jobs=-1),
    "xgboost": XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        random_state=42, tree_method="hist",
    ),
}
PREPROCESS = {
    "그대로": lambda text: text,
    "주체 통일": preprocess.unify_subject,
    "어미 정리": preprocess.remove_endings,
    "조사 제거": preprocess.remove_josa,
    "셋 다": preprocess.apply_all,
}


def run(classifier=None, clean=lambda text: text):
    """13개 문서를 돌아가며 평가하고 (조항, 예측 라벨 번호) 목록을 돌려준다."""
    results = []
    for _, train, _, test in split_by_document(load_labels()):
        model = build_model()
        fit_options = {}
        labels = [LABELS.index(r["label"]) for r in train]
        if classifier is not None:
            model.steps[-1] = ("classifier", classifier)
        if isinstance(classifier, XGBClassifier):
            # XGBoost에는 class_weight가 없어서 건별 가중치로 같은 효과를 준다.
            fit_options["classifier__sample_weight"] = compute_sample_weight("balanced", labels)
        model.fit([clean(r["text"]) for r in train], labels, **fit_options)
        results += zip(test, model.predict([clean(r["text"]) for r in test]).tolist())
    return results


def score(results):
    gold = [LABELS.index(row["label"]) for row, _ in results]
    predicted = [label for _, label in results]
    three = f1_score(gold, predicted, average="macro")
    two = f1_score([g > 0 for g in gold], [p > 0 for p in predicted], average="macro")
    return f"3분류 {three:.3f} / 2분류 {two:.3f}"


def top_words(count=15):
    """처음 보는 문서를 판정할 때 라벨마다 크게 작용한 단어를 모은다.

    단어의 작용 = TF-IDF 값 x (고른 라벨의 계수 - 두 번째 후보 라벨의 계수)
    """
    totals = {label: Counter() for label in LABELS}
    for _, train, _, test in split_by_document(load_labels()):
        model = build_model()
        model.fit([r["text"] for r in train], [r["label"] for r in train])
        features, classifier = model[0], model[-1]
        names = features.get_feature_names_out()
        matrix = features.transform([r["text"] for r in test]).tocsr()
        for row, scores in zip(matrix, classifier.decision_function(matrix)):
            second, first = scores.argsort()[-2:]
            difference = classifier.coef_[first] - classifier.coef_[second]
            for index, value in zip(row.indices, row.data):
                if names[index].startswith("word__"):
                    word = names[index].removeprefix("word__")
                    totals[classifier.classes_[first]][word] += value * difference[index]
    for label, words in totals.items():
        print(f"{label}: {', '.join(word for word, _ in words.most_common(count))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["models", "preprocess", "words"])
    what = parser.parse_args().what
    if what == "models":
        for name, classifier in MODELS.items():
            results = run(classifier)
            write_jsonl(
                ROOT / "results" / f"{name}.jsonl",
                [{"id": row["id"], "pred": LABELS[label]} for row, label in results],
            )
            print(f"{name}: {score(results)}", flush=True)
    elif what == "preprocess":
        for name, clean in PREPROCESS.items():
            print(f"{name}: {score(run(clean=clean))}", flush=True)
    else:
        top_words()


if __name__ == "__main__":
    main()
