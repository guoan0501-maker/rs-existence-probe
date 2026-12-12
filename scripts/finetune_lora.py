# -*- coding: utf-8 -*-
"""极小规模 QLoRA/LoRA 微调（Qwen2.5-VL），用于测“适配后存在性先验是否漂移”

特点：
- 纯 transformers + peft，不依赖 LLaMA-Factory，避免版本冲突
- 只训 LoRA adapter，视觉塔冻结
- 单卡即可；3B 模型 bf16 + grad checkpointing 约 12–16 GB 显存

用法：
  python finetune_lora.py --data subset_train.jsonl --img-root data/train_images \
      --model models/Qwen2.5-VL-3B-Instruct --out models/qwen3b-lora-adapter --epochs 1
"""
import os, json, argparse, io, sys, random
import torch
from torch.utils.data import Dataset
from transformers import AutoProcessor, AutoModelForImageTextToText, TrainingArguments, Trainer
from PIL import Image
from peft import LoraConfig, get_peft_model

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


class VLDSFT(Dataset):
    def __init__(self, path, img_root):
        self.rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        self.img_root = img_root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = os.path.join(self.img_root, os.path.basename(r["images"][0]))
        msgs = []
        for m in r["messages"]:
            c = m["content"].replace("<image>", "").strip()
            if m["role"] == "user":
                msgs.append({"role": "user", "content": [{"type": "image", "image": img},
                                                         {"type": "text", "text": c}]})
            else:
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": c}]})
        return {"messages": msgs, "image": img}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="subset_train.jsonl")
    ap.add_argument("--img-root", default="data/train_images")
    ap.add_argument("--model", default="models/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out", default="models/qwen3b-lora-adapter")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-pixels", type=int, default=200704)
    ap.add_argument("--max-steps", type=int, default=-1, help="固定训练步数，用于控制变量实验")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    try:
        proc.image_processor.max_pixels = a.max_pixels
        proc.image_processor.min_pixels = 20032
        print("max_pixels =", proc.image_processor.max_pixels)
    except Exception as e:
        print("设置 max_pixels 失败:", e)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    model.gradient_checkpointing_enable()

    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    ds = VLDSFT(a.data, a.img_root)
    if a.limit:
        ds.rows = ds.rows[:a.limit]
    print("训练样本:", len(ds))

    pad_id = proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id

    def collate(batch):
        texts, images = [], []
        for b in batch:
            t = proc.apply_chat_template(b["messages"], tokenize=False, add_generation_prompt=False)
            texts.append(t)
            images.append(Image.open(b["image"]).convert("RGB"))
        inputs = proc(text=texts, images=images, return_tensors="pt", padding=True,
                      truncation=True, max_length=a.max_len)
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        inputs["labels"] = labels
        return inputs

    args = TrainingArguments(
        output_dir=a.out + "_ckpt", num_train_epochs=a.epochs,
        per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.accum,
        learning_rate=a.lr, bf16=True, logging_steps=20, save_strategy="no",
        remove_unused_columns=False, dataloader_num_workers=a.workers, dataloader_pin_memory=True,
        gradient_checkpointing=True, report_to="none", warmup_ratio=0.03,
        max_steps=a.max_steps, seed=a.seed, data_seed=a.seed)

    tr = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate)
    tr.train()
    model.save_pretrained(a.out)
    proc.save_pretrained(a.out)
    print("adapter 已保存:", a.out)


if __name__ == "__main__":
    main()
