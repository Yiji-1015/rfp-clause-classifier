"""Qwen2.5-7B를 LoRA로 파인튜닝한다. GPU가 필요하다.

RoBERTa와 다른 점은 두 가지다.
- 라벨의 뜻을 프롬프트로 함께 준다.
- 답을 자유롭게 쓰게 하지 않고, 세 라벨 중 확률이 가장 높은 것을 고른다.
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from data import LABELS, ROOT, load_labels, split_by_document, write_jsonl
from train_roberta import label_weights, set_seed

SYSTEM = """당신은 공공기관 AI·IT 사업 제안요청서(RFP)의 요구사항 조항을 검토하는 제안 실무자다.
조항 하나를 읽고 다음 셋 중 하나로 판정한다.
- 통상수용: 표준 기술·일반 관행으로 별도 원가나 협상 없이 받아들이는 조항. 상투적 보안·품질·문서 조항 포함.
- 견적반영: 추가 원가(인력, 장비, 라이선스, 기간, 외부 용역)가 계산되는 조항. 원가만 잡히면 계약 조건 문제는 아니다.
- 계약·질의검토: 계약 전에 확인·질의가 필요한 조항. 특정 벤더·제품 지정이나 단일 공급자, 발주기관이 정한 검수·성능 기준 수치, 구현 범위·책임이 열려 있음, 법·규제·외부기관 승인, 무제한 의무.
판정 라벨만 답한다."""


def build_prompt(tokenizer, text, max_length):
    ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length).input_ids
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"[조항]\n{tokenizer.decode(ids)}\n\n판정:"},
    ]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return list(tokenizer(prompt, add_special_tokens=False).input_ids)


def pad(sequences, pad_id, device):
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad_id)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, sequence in enumerate(sequences):
        ids[i, : len(sequence)] = torch.tensor(sequence)
        mask[i, : len(sequence)] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def predict(model, prompts, answers, pad_id, device, batch_size):
    """조항마다 세 라벨을 붙여 보고, 확률이 가장 높은 라벨을 고른다."""
    model.eval()
    predicted = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        ids, mask = pad([p + a for p in chunk for a in answers], pad_id, device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        for i, prompt in enumerate(chunk):
            scores = []
            for j, answer in enumerate(answers):
                begin = len(prompt) - 1
                row = logits[i * len(answers) + j, begin : begin + len(answer)].float()
                target = torch.tensor(answer, device=device).unsqueeze(1)
                scores.append(row.log_softmax(-1).gather(1, target).sum().item())
            predicted.append(int(np.argmax(scores)))
    return predicted


def batch_loss(model, prompts, golds, answers, weights, pad_id, device):
    """라벨 글자에서만 오차를 계산한다. 조항 본문은 맞히게 하지 않는다."""
    ids, mask = pad([p + answers[g] for p, g in zip(prompts, golds)], pad_id, device)
    logits = model(input_ids=ids, attention_mask=mask).logits
    losses = []
    for i, (prompt, gold) in enumerate(zip(prompts, golds)):
        begin, answer = len(prompt) - 1, torch.tensor(answers[gold], device=device)
        losses.append(F.cross_entropy(logits[i, begin : begin + len(answer)].float(), answer))
    weight = weights[torch.tensor(golds, device=device)]
    return (torch.stack(losses) * weight).sum() / weight.sum()


def train_one(fold, train, validation, test, args, device):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id
    answers = [
        tokenizer(label, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
        for label in LABELS
    ]

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    # 원래 가중치는 그대로 두고, 작은 행렬(LoRA)만 학습한다.
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"
    ))

    def encode(rows):
        prompts = [build_prompt(tokenizer, r["text"], args.max_length) for r in rows]
        return prompts, [LABELS.index(r["label"]) for r in rows]

    train_prompts, train_golds = encode(train)
    validation_prompts, validation_golds = encode(validation)
    test_prompts, _ = encode(test)
    weights = label_weights(train, device)

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    batches = -(-len(train) // args.batch_size)
    total_steps = -(-batches // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    rng = np.random.default_rng(args.seed + fold)
    best_score, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        for step in range(1, batches + 1):
            index = order[(step - 1) * args.batch_size : step * args.batch_size]
            loss = batch_loss(
                model, [train_prompts[i] for i in index], [train_golds[i] for i in index],
                answers, weights, pad_id, device,
            )
            (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == batches:
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        predicted = predict(model, validation_prompts, answers, pad_id, device, args.batch_size)
        score = f1_score(
            validation_golds, predicted, labels=range(len(LABELS)), average="macro", zero_division=0
        )
        print(f"  epoch {epoch}: 검증 macro F1 {score:.3f}")
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

    set_peft_model_state_dict(model, best_state)
    return predict(model, test_prompts, answers, pad_id, device, args.batch_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="동작 확인용. 문서 하나에서 이만큼만 쓴다")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    predictions = []
    for fold, (document, train, validation, test) in enumerate(split_by_document(load_labels())):
        if args.limit:
            train, validation, test = (x[: args.limit] for x in (train[::9], validation, test))
        print(f"{document}: 학습 {len(train)} / 검증 {len(validation)} / 평가 {len(test)}")
        predicted = train_one(fold, train, validation, test, args, device)
        predictions += [{"id": r["id"], "pred": LABELS[p]} for r, p in zip(test, predicted)]
        if args.limit:
            print("동작 확인만 하고 저장하지 않는다.")
            return
    write_jsonl(ROOT / "results" / "qwen_lora.jsonl", predictions)


if __name__ == "__main__":
    main()
