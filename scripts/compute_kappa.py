# -*- coding: utf-8 -*-
"""读取人工标注结果，计算与探针标签的一致率与 Kappa"""
import json, os, io, sys, collections

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = os.environ.get("ANNOT_ROOT", ".")
gt_p = os.path.join(ROOT, "标注对照_含真值.json")
human_p = os.path.join(ROOT, "annotation_result.json")


def kappa(a, b, labels):
    n = len(a)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe != 1 else 1.0


def main():
    if not os.path.exists(human_p):
        print("没找到 annotation_result.json，请先标注并导出。")
        return
    gt = {d["i"]: d for d in json.load(open(gt_p, encoding="utf-8"))}
    hum = json.load(open(human_p, encoding="utf-8"))
    hum = [h for h in hum if h.get("human")]

    pairs = [(gt[h["i"]], h["human"]) for h in hum if h["i"] in gt]
    print("标注条数：%d / %d" % (len(pairs), len(gt)))

    # 去掉"看不出"，只比较有明确答案的
    clear = [(g, h) for g, h in pairs if h != "unsure"]
    print("其中可判定：%d 条，看不出：%d 条（%.1f%%）" %
          (len(clear), len(pairs) - len(clear), (len(pairs) - len(clear)) / max(1, len(pairs)) * 100))

    ours = [("yes" if g["_label"] == 1 else "no") for g, h in clear]
    theirs = [h for g, h in clear]
    agree = sum(1 for x, y in zip(ours, theirs) if x == y)
    print("\n一致率：%.4f（%d / %d）" % (agree / len(clear), agree, len(clear)))
    k = kappa(ours, theirs, ["yes", "no"])
    print("Cohen's Kappa：%.4f" % k)

    # 按来源拆
    print("\n按负样本来源：")
    d = collections.defaultdict(lambda: [0, 0])
    for g, h in clear:
        key = "正样本" if g["_label"] == 1 else g["_src"]
        d[key][1] += 1
        if ("yes" if g["_label"] == 1 else "no") == h:
            d[key][0] += 1
    for kk, (a, b) in d.items():
        print("  %-22s %d/%d = %.3f" % (kk, a, b, a / b))

    # 分歧样本
    dis = [(g, h) for g, h in clear if ("yes" if g["_label"] == 1 else "no") != h]
    print("\n分歧样本 %d 条，前 10 条：" % len(dis))
    for g, h in dis[:10]:
        print("  标签=%-3s 人=%-4s | %s | %s" %
              ("有" if g["_label"] == 1 else "没有", h, g["cls"], g["q"][:60]))

    print("\n判读：Kappa > 0.75 视为一致性良好；0.6–0.75 可接受；< 0.6 需检查探针构造。")


if __name__ == "__main__":
    main()
