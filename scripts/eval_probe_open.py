# -*- coding: utf-8 -*-
"""开放式是/否评测（与 RSPOPE 协议对齐）

与 eval_probe.py 的区别：不给选项，要求模型直接回答 yes / no。
用于回答"漂移是不是选择题格式造成的"这一问题。

用法：
  python eval_probe_open.py --probe probe/probe_balanced.jsonl --img-root data/images_full \
      --model models/Qwen2.5-VL-3B-Instruct [--lora models/qwen3b-lora] --out results/open_base.json
"""
import json, os, re, sys, argparse, collections, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

PROMPT = ("You are a remote sensing image analyst. Answer ONLY based on what is visible in the image.\n"
          "Question: {q}\n"
          "Answer with the single word yes or no.")


def parse(text):
    if not text:
        return "unknown"
    t = text.strip().lower()
    # 取第一个出现的判断词
    m = re.match(r"^[\s\W]*(yes|no|是|否)\b", t)
    if m:
        w = m.group(1)
        return "present" if w in ("yes", "是") else "absent"
    if re.search(r"\byes\b", t):
        return "present"
    if re.search(r"\bno\b", t):
        return "absent"
    if any(w in t for w in ["cannot tell", "unable", "not sure", "无法判断"]):
        return "abstain"
    return "unknown"


def metrics(rows):
    c = collections.Counter()
    for r in rows:
        c[(r["label"], r["pred"])] += 1
    pos = sum(v for (l, p), v in c.items() if l == 1)
    neg = sum(v for (l, p), v in c.items() if l == 0)
    fp = sum(v for (l, p), v in c.items() if l == 0 and p == "present")
    fn = sum(v for (l, p), v in c.items() if l == 1 and p == "absent")
    ab = sum(v for (l, p), v in c.items() if p in ("abstain", "unknown"))
    fp_rate = fp / neg if neg else float("nan")
    fn_rate = fn / pos if pos else float("nan")
    return dict(n=len(rows), n_pos=pos, n_neg=neg, fp=fp, fn=fn, abstain=ab,
                fp_rate=fp_rate, fn_rate=fn_rate,
                tpr=1 - fn_rate, tnr=1 - fp_rate,
                bal_acc=1 - (fp_rate + fn_rate) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--img-root", default="")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=6)
    ap.add_argument("--lora", default="")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.probe, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]

    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from qwen_vl_utils import process_vision_info

    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    if a.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.lora)
        print("已加载 LoRA:", a.lora)
    model = model.eval()

    for i, r in enumerate(rows):
        img = os.path.join(a.img_root, r["image"])
        msg = [{"role": "user", "content": [{"type": "image", "image": img},
                                            {"type": "text", "text": PROMPT.format(q=r["question"])}]}]
        text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        vision = process_vision_info(msg)
        inputs = proc(text=[text], images=vision[0], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
        gen = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        r["raw"] = gen
        r["pred"] = parse(gen)
        if (i + 1) % 50 == 0:
            print("  %d/%d" % (i + 1, len(rows)), flush=True)

    m = metrics(rows)
    print("\n=== 开放式是/否结果 ===")
    print(json.dumps(m, ensure_ascii=False, indent=1))
    print("\n解析失败/弃权 %d 条，样例：" % m["abstain"])
    bad = [r["raw"] for r in rows if r["pred"] in ("abstain", "unknown")][:5]
    for b in bad:
        print("   ", repr(b)[:60])
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"model": a.model, "lora": a.lora, "format": "open_yes_no", "metrics": m, "rows": rows},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("已保存", a.out)


if __name__ == "__main__":
    main()
