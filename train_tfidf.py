"""기준 모델: TF-IDF + 로지스틱 회귀. CPU로 몇 분이면 끝난다."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from data import ROOT, load_labels, split_by_document, write_jsonl


def build_model():
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2, sublinear_tf=True)),
    ])
    # balanced: 건수가 적은 라벨의 오답에 더 큰 벌점을 준다.
    classifier = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42)
    return make_pipeline(features, classifier)


def main():
    predictions = []
    for document, train, _, test in split_by_document(load_labels()):
        model = build_model()
        model.fit([r["text"] for r in train], [r["label"] for r in train])
        predicted = model.predict([r["text"] for r in test])
        predictions += [{"id": r["id"], "pred": str(p)} for r, p in zip(test, predicted)]
        print(f"{document}: {len(test)}건")
    write_jsonl(ROOT / "results" / "tfidf.jsonl", predictions)


if __name__ == "__main__":
    main()
