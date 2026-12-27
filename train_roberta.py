"""RoBERTa-large를 분류 모델로 파인튜닝한다. GPU가 필요하다."""

import argparse
import copy
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from data import LABELS, ROOT, load_labels, split_by_document, write_jsonl


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_weights(rows, device):
    """건수가 적은 라벨의 오답에 더 큰 벌점을 준다. 학습 문서의 분포만 본다."""
    labels = [LABELS.index(r["label"]) for r in rows]
    weights = compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=labels)
    return torch.tensor(weights, dtype=torch.float, device=device)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    predicted = []
    for batch, _ in loader:
        predicted += model(**batch.to(device)).logits.argmax(dim=-1).tolist()
    return predicted


def train_one(train, validation, test, args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS)
    ).to(device)

    def collate(rows):
        texts = [r["text"] for r in rows]
        batch = tokenizer(
            texts, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt"
        )
        return batch, torch.tensor([LABELS.index(r["label"]) for r in rows])

    train_loader = DataLoader(train, args.batch_size, shuffle=True, collate_fn=collate)
    validation_loader = DataLoader(validation, args.batch_size, collate_fn=collate)
    test_loader = DataLoader(test, args.batch_size, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = -(-len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=label_weights(train, device))
    answers = [LABELS.index(r["label"]) for r in validation]

    best_score, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, (batch, labels) in enumerate(train_loader, 1):
            loss = loss_fn(model(**batch.to(device)).logits, labels.to(device))
            # 작은 배치 여러 개의 기울기를 모아서 한 번에 갱신한다.
            (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        score = f1_score(
            answers, predict(model, validation_loader, device),
            labels=range(len(LABELS)), average="macro", zero_division=0,
        )
        print(f"  epoch {epoch}: 검증 macro F1 {score:.3f}")
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    # 검증 점수가 가장 좋았던 시점으로 되돌려, 처음 보는 문서를 한 번만 평가한다.
    model.load_state_dict(best_state)
    return predict(model, test_loader, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="klue/roberta-large")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="roberta_large.jsonl")
    parser.add_argument("--limit", type=int, help="동작 확인용. 문서 하나에서 이만큼만 쓴다")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    predictions = []
    for document, train, validation, test in split_by_document(load_labels()):
        if args.limit:
            train, validation, test = (x[: args.limit] for x in (train[::9], validation, test))
        print(f"{document}: 학습 {len(train)} / 검증 {len(validation)} / 평가 {len(test)}")
        predicted = train_one(train, validation, test, args, device)
        predictions += [{"id": r["id"], "pred": LABELS[p]} for r, p in zip(test, predicted)]
        if args.limit:
            print("동작 확인만 하고 저장하지 않는다.")
            return
    write_jsonl(ROOT / "results" / args.output, predictions)


if __name__ == "__main__":
    main()
