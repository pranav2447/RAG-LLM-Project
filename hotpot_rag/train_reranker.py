"""Optional: fine-tune the cross-encoder reranker on HotpotQA TRAIN.

Each train question gives 2 positive paragraphs (supporting facts) and 8 hard negatives
(the distractor paragraphs, which were chosen to look relevant). Train with binary
cross-entropy, then pass the saved folder to run_eval.py via --reranker_model.

    python train_reranker.py --n_train 20000 --reranker_model BAAI/bge-reranker-base \
        --out_dir outputs/reranker-hotpot
    python run_eval.py --reranker_model outputs/reranker-hotpot ...

Report both the off-the-shelf and the fine-tuned reranker: the fine-tuned one only helps
M3/M4, so it changes the comparison and should be stated explicitly.
"""
import argparse

from rag.data import load_hotpot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--train_path", default="")
    ap.add_argument("--reranker_model", default="BAAI/bge-reranker-base")
    ap.add_argument("--out_dir", default="outputs/reranker-hotpot")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=13)  # differs from the tuning sample seed
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
                                                     CrossEncoderTrainingArguments)
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    train = load_hotpot("train", args.n_train, args.seed, args.train_path or None)
    q, p, y = [], [], []
    for ex in train:
        gold = set(ex.gold_titles)
        for title, sents in ex.context:
            q.append(ex.question)
            p.append(f"{title}: {' '.join(sents)}")
            y.append(1.0 if title in gold else 0.0)
    ds = Dataset.from_dict({"query": q, "passage": p, "label": y}).shuffle(seed=args.seed)
    n_pos = sum(y)
    print(f"{len(ds)} pairs ({int(n_pos)} positive) from {len(train)} questions")

    model = CrossEncoder(args.reranker_model, num_labels=1, max_length=args.max_length)
    loss = BinaryCrossEntropyLoss(model, pos_weight=torch.tensor((len(y) - n_pos) / n_pos))
    targs = CrossEncoderTrainingArguments(
        output_dir=args.out_dir + "-ckpt", num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, learning_rate=args.lr,
        warmup_ratio=0.1, bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        logging_steps=100, save_strategy="no", seed=args.seed, report_to="none")
    CrossEncoderTrainer(model=model, args=targs, train_dataset=ds, loss=loss).train()
    model.save_pretrained(args.out_dir)
    print(f"Saved fine-tuned reranker to {args.out_dir}")


if __name__ == "__main__":
    main()
