# -*- coding: utf-8 -*-
"""源任务收益评测：适配到底让模型在 VRSBench 官方任务上变强了没有

做法：从 EVAL_vqa 里按题型分层抽样（排除 object existence，那部分由探针单独测），
同一批题分别问 base 和 LoRA，比较 exact-match 准确率。

输出：results/source_task.json + 控制台表
"""
import json, os, re, random, io, sys, argparse, collections
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from qwen_vl_utils import process_vision_info

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
PROMPT = "{q}\nAnswer briefly with a short phrase."


def norm(s):
    s = str(s).strip().lower()
    s = re.sub(r"[^\w\s\-]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def match(pred, gt):
    p, g = norm(pred), norm(gt)
    if not p or not g:
        return False
    if p == g:
        return True
    # 数字题：允许 "3" 与 "there are 3 vehicles" 匹配
    if g.isdigit():
        return bool(re.search(r"\b" + g + r"\b", p))
    # 是非题
    if g in ("yes", "no"):
        return p.startswith(g)
    return g in p or p in g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/autodl-tmp/rs")
    ap.add_argument("--model", default="models/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--lora", default="models/qwen3b-lora")
    ap.add_argument("--img-root", default="data/images_full")
    ap.add_argument("--per-type", type=int, default=40)
    ap.add_argument("--max-types", type=int, default=8)
    a = ap.parse_args()
    os.chdir(a.root)

    vqa = json.load(open("data/VRSBench/VRSBench_EVAL_vqa.json", encoding="utf-8"))
    have = set(os.listdir(a.img_root))
    pool = [r for r in vqa if r["image_id"] in have and str(r["ground_truth"]).strip()]
    by = collections.defaultdict(list)
    for r in pool:
        by[r["type"]].append(r)
    types = [t for t, _ in collections.Counter(r["type"] for r in pool).most_common(a.max_types)]
    random.seed(0)
    pick = []
    for t in types:
        pick += random.sample(by[t], min(a.per_type, len(by[t])))
    print("题型: %s" % types)
    print("抽样 %d 条" % len(pick))

    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()

    def run(m):
        out = []
        for i, r in enumerate(pick):
            img = os.path.join(a.img_root, r["image_id"])
            msg = [{"role": "user", "content": [{"type": "image", "image": img},
                                                {"type": "text", "text": PROMPT.format(q=r["question"])}]}]
            text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            vis = process_vision_info(msg)
            inp = proc(text=[text], images=vis[0], return_tensors="pt").to(m.device)
            with torch.no_grad():
                o = m.generate(**inp, max_new_tokens=16, do_sample=False)
            s = proc.batch_decode(o[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
            out.append(s.replace("\n", " ")[:40])
            if (i + 1) % 50 == 0:
                print("  %d/%d" % (i + 1, len(pick)), flush=True)
        return out

    print("=== base ===")
    base = run(model)
    from peft import PeftModel
    model2 = PeftModel.from_pretrained(model, a.lora).eval()
    print("=== LoRA ===")
    lora = run(model2)

    def acc(preds):
        d = collections.defaultdict(lambda: [0, 0])
        for r, p in zip(pick, preds):
            ok = match(p, r["ground_truth"])
            d[r["type"]][1] += 1
            d[r["type"]][0] += int(ok)
        tot_ok = sum(v[0] for v in d.values()); tot = sum(v[1] for v in d.values())
        return tot_ok / tot, {k: v[0] / v[1] for k, v in d.items()}

    ab, db = acc(base)
    al, dl = acc(lora)
    print("\n%-26s %-10s %-10s %-8s" % ("题型", "base", "LoRA", "Δ"))
    print("-" * 58)
    for t in types:
        print("%-26s %-10.3f %-10.3f %+.3f" % (t, db[t], dl[t], dl[t] - db[t]))
    print("-" * 58)
    print("%-26s %-10.3f %-10.3f %+.3f" % ("总体", ab, al, al - ab))

    json.dump({"overall_base": ab, "overall_lora": al,
               "by_type_base": db, "by_type_lora": dl, "n": len(pick), "types": types,
               "rows": [{"image": r["image_id"], "q": r["question"], "gt": r["ground_truth"],
                         "type": r["type"], "base": b, "lora": l}
                        for r, b, l in zip(pick, base, lora)]},
              open("results/source_task.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n已保存 results/source_task.json")


if __name__ == "__main__":
    main()
