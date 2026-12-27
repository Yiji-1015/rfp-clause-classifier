"""Claude로 조항에 라벨을 단다.

조항마다 라벨별로 가장 비슷한 예시를 하나씩(모두 3개) 찾아 프롬프트에 넣는다.
같은 제안요청서에서 나온 예시는 쓰지 않는다.

    python label.py            프롬프트만 출력 (비용 없음)
    python label.py --run      실제로 라벨링 (ANTHROPIC_API_KEY 필요)
"""

import argparse
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data import LABELS, ROOT, load_labels, read_jsonl

MODEL = "claude-sonnet-5"

HEADER = """[참고 사례]
아래는 다른 기관 RFP에서 이미 검토가 끝난 요구사항과 그 판정이다. 판정 기준의 눈높이를 맞추는 용도로만 쓴다.
사례와 문구가 비슷해도 제공 주체, 무상 범위, 수량 상한, 검수 기준, 책임 범위가 다르면 판정은 달라야 한다.
사례의 판정을 그대로 따라가지 말고, 아래 대상 요구사항의 원문에 근거해 판단한다.
"""


class LabelResult(BaseModel):
    requirement_uid: str
    primary_action: Literal["통상수용", "견적반영", "계약·질의검토"]
    blockers: list[Literal["범위·책임", "검수·성능기준", "기술실현성", "라이선스·공급", "공급자종속"]]
    cost_basis: Literal[
        "없음", "고급·전문인력", "장비·인프라", "라이선스", "외부인증", "외주·전문기관", "복합"
    ]
    domain_dependency: Literal["높음", "보통", "낮음"]
    build_difficulty: Literal["높음", "보통", "낮음"]
    reasoning: str


def final_label(result):
    """Claude가 고른 라벨이 근거와 어긋나지 않도록, 근거에서 라벨을 다시 정한다."""
    if result.blockers:
        return "계약·질의검토"
    if result.cost_basis != "없음":
        return "견적반영"
    return "통상수용"


class ExampleFinder:
    def __init__(self, examples):
        self.examples = examples
        texts = [f"{e['name']} {e['text']}" for e in examples]
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)
        self.matrix = hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)])

    def find(self, row):
        # row["text"]는 '요구사항명 + 본문'이다. 실제 라벨링 때는 글머리 기호를 정리하기 전
        # 원문으로 찾았기 때문에, 고른 예시가 일부 다를 수 있다.
        target = hstack([self.word.transform([row["text"]]), self.char.transform([row["text"]])])
        scores = cosine_similarity(target, self.matrix)[0]
        found = []
        for label in LABELS:
            candidates = [
                (score, example)
                for score, example in zip(scores, self.examples)
                if example["label"] == label and example["document"] != row["document"]
            ]
            found.append(max(candidates, key=lambda pair: pair[0])[1])
        return found


def build_message(row, examples):
    lines = [HEADER]
    for number, example in enumerate(examples, 1):
        lines.append(
            f"\n사례 {number}\n요구사항명: {example['name']}\n내용: {example['text']}\n"
            f"판정: {example['label']}\n이유: {example['reason']}"
        )
    lines.append(f"\n\n[대상 요구사항]\n[요구사항 ID]: {row['id']}\n[요구사항 내용]:\n{row['text']}")
    return "\n".join(lines)


def ask_claude(client, prompt, message):
    response = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        system=[{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": message}],
        output_format=LabelResult,
    )
    return response.parsed_output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--run", action="store_true", help="실제로 Claude를 호출한다")
    args = parser.parse_args()

    prompt = (ROOT / "labeling_prompt.txt").read_text(encoding="utf-8")
    finder = ExampleFinder(read_jsonl(ROOT / "data" / "examples.jsonl"))
    client = None
    if args.run:
        from anthropic import Anthropic

        load_dotenv()
        client = Anthropic()

    for row in load_labels()[: args.limit]:
        message = build_message(row, finder.find(row))
        if client is None:
            print(message)
            continue
        result = ask_claude(client, prompt, message)
        print(row["id"], final_label(result), "-", result.reasoning)


if __name__ == "__main__":
    main()
