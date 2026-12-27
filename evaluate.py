"""저장된 예측으로 점수를 계산한다. GPU 없이 바로 돌아간다."""

from statistics import mean

from sklearn.metrics import f1_score, precision_score, recall_score

from data import LABELS, ROOT, load_labels, read_jsonl

MODELS = {
    "로지스틱 회귀": "tfidf.jsonl",
    "SVM": "svm.jsonl",
    "XGBoost": "xgboost.jsonl",
    "랜덤 포레스트": "random_forest.jsonl",
    "RoBERTa-base": "roberta_base.jsonl",
    "RoBERTa-large": "roberta_large.jsonl",
    "Qwen2.5-7B LoRA": "qwen_lora.jsonl",
}


def needs_review(label):
    """견적반영과 계약·질의검토는 둘 다 사람이 봐야 하는 조항이다."""
    return label != "통상수용"


def main():
    rows = {r["id"]: r for r in load_labels() if not r["used_as_example"]}
    documents = sorted({r["document"] for r in rows.values()})
    gold = [needs_review(r["label"]) for r in rows.values()]
    print(f"평가 {len(rows)}건, 그중 검토 필요 {sum(gold)}건\n")

    for name, file in MODELS.items():
        predicted = {p["id"]: p["pred"] for p in read_jsonl(ROOT / "results" / file)}
        assert predicted.keys() == rows.keys(), f"{file}: 평가할 조항과 예측이 맞지 않습니다."
        binary = [needs_review(predicted[i]) for i in rows]
        by_document = [
            f1_score(
                [needs_review(r["label"]) for r in rows.values() if r["document"] == d],
                [needs_review(predicted[i]) for i, r in rows.items() if r["document"] == d],
                average="macro",
            )
            for d in documents
        ]
        by_label = f1_score(
            [r["label"] for r in rows.values()], [predicted[i] for i in rows],
            labels=LABELS, average=None,
        )
        found = sum(g and p for g, p in zip(gold, binary))
        print(name)
        each = ", ".join(f"{label} {value:.3f}" for label, value in zip(LABELS, by_label))
        print(f"  3분류 macro F1 {mean(by_label):.3f} ({each})")
        print(f"  2분류 macro F1 {f1_score(gold, binary, average='macro'):.3f} (문서별 평균 {mean(by_document):.3f})")
        print(f"  재현율 {recall_score(gold, binary):.3f} ({found}/{sum(gold)}), 정밀도 {precision_score(gold, binary):.3f}, 검토 표시 {sum(binary)}건\n")


if __name__ == "__main__":
    main()
