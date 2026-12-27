"""라벨 데이터를 읽고, 문서 단위로 학습·검증·평가를 나눈다."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ("통상수용", "견적반영", "계약·질의검토")


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_labels():
    return read_jsonl(ROOT / "data" / "labels.jsonl")


def split_by_document(rows):
    """제안요청서 13개 중 1개는 평가, 1개는 검증, 나머지 11개는 학습에 쓴다.

    같은 제안요청서의 비슷한 문장이 학습과 평가에 나뉘어 들어가는 것을 막는다.
    13개 문서가 한 번씩 평가 문서가 되므로 13번 반복한다.
    라벨링할 때 예시로 쓴 조항은 검증과 평가에서 뺀다.
    """
    documents = sorted({row["document"] for row in rows})
    for i, test_document in enumerate(documents):
        validation_document = documents[(i + 1) % len(documents)]
        held_out = (test_document, validation_document)
        train = [r for r in rows if r["document"] not in held_out]
        validation = [
            r for r in rows if r["document"] == validation_document and not r["used_as_example"]
        ]
        test = [r for r in rows if r["document"] == test_document and not r["used_as_example"]]
        yield test_document, train, validation, test
