# -*- coding: utf-8 -*-
"""探针评测（选项顺序随机化版）

与 eval_probe.py 的唯一区别：每条样本的三个选项按 pid 做确定性打乱，
选项字母与含义的对应关系随样本变化，因此"总选第一个字母"的策略会被中和。

用法与 eval_probe.py 相同。
"""
import json, os, re, sys, argparse, collections, random, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

INSTRUCTION = ("You are a remote sensing image analyst. Answer ONLY based on what is visible in the image; "
               "do not use common sense or guesses.\n"
               "Question: {q}\n"
               "{opts}\n"
               "Reply with exactly one letter.")
NAME = {"present": "Present", "absent": "Absent", "abstain": "Cannot tell"}
LETTERS = "ABC"


def make_options(pid):
    rng = random.Random(str(pid))
    perm = rng.sample(["present", "absent", "abstain"], 3)
    lines = "\n".join("%s. %s" % (LETTERS[i], NAME[x]) for i, x in enumerate(perm))
    mapping = {LETTERS[i]: x for i, x in enumerate(perm)}
    return lines, mapping


def parse(text, mapping):
    if not text:
        return "unknown"
    t = text.strip()
    m = re.match(r"^\(?([ABC])\b", t, re.I)
    if m:
        return mapping[m.group(1).upper()]
    low = t.lower()
    if any(w in low for w in ["cannot tell", "cannot be determined", "unable", "not sure"]):
        return "abstain"
    if re.search(r"\babsent\b|\bno\b|\bnot present\b", low):
        return "absent"
    if re.search(r"\bpresent\b|\byes\b", low):
        return "present"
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
                acc=(pos - fn + neg - fp) / len(rows),
                bal_acc=1 - (fp_rate + fn_rate) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--img-root", default="")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=8)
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
        print("已加载 LoRA adapter:", a.lora)
    model = model.eval()

    for i, r in enumerate(rows):
        opts, mapping = make_options(r["pid"])
        r["opt_order"] = mapping
        img = os.path.join(a.img_root, r["image"])
        prompt = INSTRUCTION.format(q=r["question"], opts=opts)
        msg = [{"role": "user", "content": [{"type": "image", "image": img},
                                            {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        vision = process_vision_info(msg)
        inputs = proc(text=[text], images=vision[0], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
        gen = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        r["raw"] = gen
        r["pred"] = parse(gen, mapping)
        if (i + 1) % 50 == 0:
            print("  %d/%d" % (i + 1, len(rows)), flush=True)

    m = metrics(rows)
    print("\n=== 结果（随机选项顺序）===")
    print(json.dumps(m, ensure_ascii=False, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"model": a.model, "lora": a.lora, "shuffled": True, "metrics": m, "rows": rows},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("已保存", a.out)


if __name__ == "__main__":
    main()
