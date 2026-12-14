"""Fine-tune a small transformer.
Usage:
  python src/finetune.py            # trains, evaluates on VALIDATION
  python src/finetune.py --final    # also evaluates on TEST (run once)
"""
import argparse, numpy as np
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding, set_seed)
import config
from utils import compute_all, save_json, save_errors

ap = argparse.ArgumentParser()
ap.add_argument("--final", action="store_true")
args = ap.parse_args()

set_seed(config.SEED)
ds = load_dataset(config.DATASET)
tok = AutoTokenizer.from_pretrained(config.MODEL_NAME)
enc = ds.map(lambda b: tok(b["text"], truncation=True, max_length=config.MAX_LEN), batched=True)
model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_NAME, num_labels=2)

def metrics(p):
    m = compute_all(p.label_ids, np.argmax(p.predictions, axis=1))
    return {k: v for k, v in m.items() if k != "confusion_matrix"}

targs = TrainingArguments(
    output_dir="outputs/checkpoints", seed=config.SEED,
    learning_rate=2e-5, num_train_epochs=3,
    per_device_train_batch_size=16, per_device_eval_batch_size=32,
    weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True, metric_for_best_model="f1_positive",
    save_total_limit=1, report_to="none",
)
trainer = Trainer(model=model, args=targs, train_dataset=enc["train"],
                  eval_dataset=enc["validation"], tokenizer=tok,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
trainer.train()

for split in (["validation", "test"] if args.final else ["validation"]):
    out = trainer.predict(enc[split])
    pred = np.argmax(out.predictions, axis=1)
    m = compute_all(ds[split]["label"], pred)
    print(split, m)
    save_json(m, f"outputs/transformer_{split}.json")
    save_errors(ds[split]["text"], ds[split]["label"], pred, f"outputs/transformer_errors_{split}.csv")

trainer.save_model("outputs/model")
