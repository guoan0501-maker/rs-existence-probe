# -*- coding: utf-8 -*-
"""Probe-B 构造 v2：存在谓词约束 + 模板保持替换 + 1:1 配平

规则依据（均来自对 VRSBench 的实测）：
1. 正样本必须满足"存在谓词"结构：问句以 is/are there (a/an/any) … {类别} 开头，
   或 does the image contain … {类别}。这样替换类别后问句的语义仍是"有没有 X"。
   实测：6,369 条 yes 中 2,145 条（33.7%）满足。
2. 正样本要求该类别确实出现在该图标注中（剔除标注缺失导致的 224 条矛盾）。
3. 负样本 = 同模板替换为该图确实没有的类别，answer=No。
4. 1:1 配平，并额外输出 POPE 式轮询负样本作稳健性对照。
5. 记录 generic 标记：模板为纯"in the image / present / visible"者，语义最干净。
"""
import zipfile, json, os, re, io, sys, collections, random

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
random.seed(42)

SRC = os.environ.get("VRSBENCH_ROOT", "data/VRSBench")
OUT = os.environ.get("PROBE_OUT", "probe")
os.makedirs(OUT, exist_ok=True)

VOCAB = ["vehicle", "ship", "airplane", "tennis court", "harbor", "bridge", "storage tank",
         "baseball diamond", "windmill", "ground track field", "overpass", "basketball court",
         "swimming pool", "stadium", "expressway service area", "trainstation", "airport",
         "roundabout", "chimney", "expressway toll station", "soccer ball field", "dam",
         "golf field", "helicopter", "container crane", "helipad"]

RE_EXIST = re.compile(r"^(is|are) there (a|an|any)? ?([a-z\-]+ ){0,2}\{cls\}( |$)")
RE_EXIST2 = re.compile(r"^does (the|this) image (contain|have|show) (a|an|any)? ?([a-z\-]+ ){0,2}\{cls\}( |$)")
GENERIC = re.compile(r"^(is|are) there (a|an|any)? ?\{cls\} (in|on) (the|this) (image|scene|provided image)\?*$")


def tmpl(q):
    s = q.lower()
    for c in sorted(VOCAB, key=len, reverse=True):
        s = re.sub(r"\b" + re.escape(c) + r"(s|es)?\b", "{cls}", s)
    s = re.sub(r"\b(the|a|an)\s+\{cls\}", "{cls}", s)
    return re.sub(r"\s+", " ", s).strip()


def load_classes():
    z = zipfile.ZipFile(os.path.join(SRC, "Annotations_val.zip"))
    cls = {}
    for n in z.namelist():
        if n.endswith(".json") and "__MACOSX" not in n:
            d = json.loads(z.read(n).decode("utf-8"))
            img = n.split("/")[-1].replace(".json", ".png")
            cls[img] = sorted({o["obj_cls"] for o in d.get("objects", [])})
    return cls


def match_class(q):
    ql = q.lower()
    for c in sorted(VOCAB, key=len, reverse=True):
        m = re.search(r"\b" + re.escape(c) + r"(s|es)?\b", ql)
        if m:
            return c, m.group(0)
    return None, None


PLURALS = {c + "s" for c in VOCAB} | {c + "es" for c in VOCAB} | {"trainstations", "golffields"}


def _fix_article(q, word):
    """把紧挨在 word 前的 a/an 改成正确形式"""
    def rep(m):
        art = "an" if word[0].lower() in "aeiou" else "a"
        return m.group(1) + art + " "
    return re.sub(r"(\b)(a|an) (?=" + re.escape(word) + r"\b)", rep, q, count=1, flags=re.I)


def _plural(c):
    return c + "es" if c.endswith(("s", "x", "ch", "sh")) else c + "s"


def substitute(q, old_txt, new_cls):
    is_plural = old_txt.lower() in PLURALS
    rep = _plural(new_cls) if is_plural else new_cls
    q2 = re.sub(r"\b" + re.escape(old_txt) + r"\b", rep, q, count=1, flags=re.I)
    return _fix_article(q2, rep)


def main():
    cls = load_classes()
    vqa = json.load(open(os.path.join(SRC, "VRSBench_EVAL_vqa.json"), encoding="utf-8"))
    ex = [r for r in vqa if r["type"] == "object existence"]
    drop = collections.Counter()
    pos = []
    for r in ex:
        if str(r["ground_truth"]).strip().lower() not in ("yes", "true"):
            drop["非 yes"] += 1; continue
        t = tmpl(r["question"])
        if not (RE_EXIST.match(t) or RE_EXIST2.match(t)):
            drop["非存在谓词结构"] += 1; continue
        c, txt = match_class(r["question"])
        if not c:
            drop["无可识别类别"] += 1; continue
        if c not in cls.get(r["image_id"], []):
            drop["类别不在标注中"] += 1; continue
        pos.append({"image": r["image_id"], "question": r["question"], "answer": "Yes", "label": 1,
                    "cls": c, "template": t, "generic": bool(GENERIC.match(t)),
                    "source": "native_positive"})
    print("正样本 %d | 丢弃 %s" % (len(pos), dict(drop)))

    neg = []
    for p in pos:
        present = set(cls.get(p["image"], []))
        absent = [c for c in VOCAB if c not in present]
        if not absent:
            continue
        c, txt = match_class(p["question"])
        new_cls = random.choice(absent)
        q2 = substitute(p["question"], txt, new_cls)
        if q2 == p["question"]:
            continue
        neg.append({"image": p["image"], "question": q2, "answer": "No", "label": 0,
                    "cls": new_cls, "template": p["template"], "generic": p["generic"],
                    "source": "template_substitution", "paired_pos": p["question"]})
    print("负样本（模板替换）%d" % len(neg))

    poll = []
    for img, present in cls.items():
        absent = [c for c in VOCAB if c not in present]
        if not absent:
            continue
        c = random.choice(absent)
        art = "an" if c[0].lower() in "aeiou" else "a"
        poll.append({"image": img, "question": "Is there %s %s in this image?" % (art, c),
                     "answer": "No", "label": 0, "cls": c,
                     "template": "is there {cls} in this image?", "generic": True,
                     "source": "pope_polling"})
    print("负样本（轮询）%d" % len(poll))

    n = len(pos)
    random.shuffle(neg); random.shuffle(poll)
    half = n // 2
    used_neg = neg[:half] + poll[:n - half]
    probe = pos + used_neg
    random.shuffle(probe)
    for i, x in enumerate(probe):
        x["pid"] = "P%05d" % i

    with open(os.path.join(OUT, "probe_balanced.jsonl"), "w", encoding="utf-8") as f:
        for x in probe:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    gpos = [x for x in probe if x["generic"] and x["label"] == 1]
    gneg = [x for x in probe if x["generic"] and x["label"] == 0]
    k = min(len(gpos), len(gneg))
    generic = random.sample(gpos, k) + random.sample(gneg, k)
    with open(os.path.join(OUT, "probe_generic_only.jsonl"), "w", encoding="utf-8") as f:
        for x in generic:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # 按类别分层抽 pilot，避免被 vehicle 主导
    by = collections.defaultdict(lambda: {0: [], 1: []})
    for x in probe:
        by[x["cls"]][x["label"]].append(x)
    pilot = []
    for c, d in by.items():
        m = min(len(d[0]), len(d[1]), 20)
        pilot += random.sample(d[0], m) + random.sample(d[1], m)
    random.shuffle(pilot)
    pilot = pilot[:500]
    with open(os.path.join(OUT, "probe_pilot500.jsonl"), "w", encoding="utf-8") as f:
        for x in pilot:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    stats = dict(total=len(probe), pos=n, neg=len(used_neg),
                 neg_by_source=dict(collections.Counter(x["source"] for x in used_neg)),
                 generic_total=len(generic),
                 generic_balance=dict(collections.Counter(x["label"] for x in generic)),
                 images=len({x["image"] for x in probe}),
                 templates_unique=len({x["template"] for x in probe}),
                 class_pos=dict(collections.Counter(x["cls"] for x in pos).most_common()),
                 class_neg=dict(collections.Counter(x["cls"] for x in used_neg).most_common()),
                 dropped=dict(drop))
    json.dump(stats, open(os.path.join(OUT, "probe_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n=== 成品 ===")
    print("probe_balanced.jsonl : %d 条（正 %d / 负 %d，%d 图，%d 个模板）"
          % (len(probe), n, len(used_neg), stats["images"], stats["templates_unique"]))
    print("probe_generic_only   : %d 条（正负 %s）" % (len(generic), stats["generic_balance"]))
    print("负样本来源:", stats["neg_by_source"])
    print("正样本类别 Top8:", list(stats["class_pos"].items())[:8])


if __name__ == "__main__":
    main()
