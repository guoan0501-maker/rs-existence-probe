# -*- coding: utf-8 -*-
"""六种选项排列全覆盖评测

对每条样本穷举三选项的 6 种排列，逐一生成，记录每种排列下的预测。
用于：区分"内容位置效应"与"某次随机排列的偶然"，并检验 排列 × 适配状态 的交互。

用法：
  python eval_probe_allperm.py --probe probe/probe_balanced.jsonl --img-root data/images_full \
      --model models/Qwen2.5-VL-3B-Instruct [--lora ...] --limit 1000 --out results/perm_base.json
"""
import json, os, re, sys, argparse, collections, itertools, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

INSTRUCTION = ("You are a remote sensing image analyst. Answer ONLY based on what is visible in the image.\n"
               "Question: {q}\n"
               "{opts}\n"
               "Reply with exactly one letter.")
NAME = {"present": "Present", "absent": "Absent", "abstain": "Cannot tell"}
LETTERS = "ABC"
PERMS = list(itertools.permutations(["present", "absent", "abstain"]))  # 6 种


def render(perm):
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
    if a.limit and a.limit < len(rows):
        step = max(1, len(rows) // a.limit)
        rows = rows[::step][:a.limit]
    print("样本数:", len(rows), "| 每条 6 种排列，合计", len(rows) * 6, "次生成")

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

    n = 0
    for r in rows:
        img = os.path.join(a.img_root, r["image"])
        r["perm_preds"] = []
        for pi, perm in enumerate(PERMS):
            opts, mapping = render(perm)
            prompt = INSTRUCTION.format(q=r["question"], opts=opts)
            msg = [{"role": "user", "content": [{"type": "image", "image": img},
                                                {"type": "text", "text": prompt}]}]
            text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            vision = process_vision_info(msg)
            inputs = proc(text=[text], images=vision[0], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
            gen = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            pred = parse(gen, mapping)
            # 记录"存在"选项落在第几位（0/1/2），用于位置分析
            pos = list(perm).index("present")
            r["perm_preds"].append({"perm": "+".join(perm), "present_pos": pos,
                                    "raw": gen.strip()[:20], "pred": pred})
            n += 1
        if n % 300 == 0:
            print("  已生成 %d 次" % n, flush=True)

    # 汇总：每种排列下的 FP，以及按"存在所在位置"聚合的 FP
    def agg(sel):
        c = collections.Counter()
        for r in rows:
            for p in r["perm_preds"]:
                if sel(p):
                    c[("neg" if r["label"] == 0 else "pos", p["pred"])] += 1
        return c

    print("\n=== 按排列位置（存在在第几位）===")
    for pos in (0, 1, 2):
        c = agg(lambda p, pos=pos: p["present_pos"] == pos)
        neg = sum(v for (l, pr), v in c.items() if l == "neg")
        fp = c.get(("neg", "present"), 0)
        posn = sum(v for (l, pr), v in c.items() if l == "pos")
        fn = c.get(("pos", "absent"), 0)
        print("  存在位于 %d: FP=%.4f (n=%d)  FN=%.4f (n=%d)" %
              (pos, fp / neg if neg else 0, neg, fn / posn if posn else 0, posn))

    print("\n=== 六种排列各自 ===")
    for pi, perm in enumerate(PERMS):
        c = agg(lambda p, pi=pi: p["perm"] == "+".join(perm))
        neg = sum(v for (l, pr), v in c.items() if l == "neg")
        fp = c.get(("neg", "present"), 0)
        print("  %-36s FP=%.4f" % ("+".join(perm), fp / neg if neg else 0))

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"model": a.model, "lora": a.lora, "n": len(rows), "rows": rows},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("已保存", a.out)


if __name__ == "__main__":
    main()
