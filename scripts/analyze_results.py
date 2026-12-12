# -*- coding: utf-8 -*-
"""Regenerate every table and headline number in the letter from per-item predictions.

Usage:
    python analyze_results.py --base shuf_base.json --after shuf_after.json

Both files must follow the schema produced by eval_probe_shuf.py:
    {"model": str, "lora": str, "rows": [{"label": 0|1, "pred": "present"|"absent"|"abstain"|"unknown",
                                          "image": str, "cls": str, "source": str, "pid": str}, ...]}
"""
import json, argparse, collections, random, statistics, os


ABSTAIN = ("abstain", "unknown")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["rows"]


def fp_cond(rows):
    """False positive rate over absent objects that received a substantive answer."""
    neg = [r for r in rows if r["label"] == 0 and r["pred"] in ("present", "absent")]
    return sum(1 for r in neg if r["pred"] == "present") / len(neg)


def fp_all(rows):
    """False positive rate over all absent objects, with abstention counted as not-present."""
    neg = [r for r in rows if r["label"] == 0]
    return sum(1 for r in neg if r["pred"] == "present") / len(neg)


def tpr(rows):
    pos = [r for r in rows if r["label"] == 1 and r["pred"] in ("present", "absent")]
    return sum(1 for r in pos if r["pred"] == "present") / len(pos)


def abst_rate(rows):
    return sum(1 for r in rows if r["pred"] in ABSTAIN) / len(rows)


def cluster_bootstrap(base, after, n_boot=2000, seed=0):
    """Image-level bootstrap over the FP difference, resampling images rather than questions."""
    def by_image(rows):
        d = collections.defaultdict(list)
        for r in rows:
            d[r["image"]].append(r)
        return d
    b, a = by_image(base), by_image(after)
    imgs = sorted(set(b) & set(a))

    def diff(sample):
        def f(m):
            rs = [r for im in sample for r in m[im]
                  if r["label"] == 0 and r["pred"] in ("present", "absent")]
            return sum(1 for r in rs if r["pred"] == "present") / len(rs)
        return f(a) - f(b)

    point = diff(imgs)
    rng = random.Random(seed)
    boots = sorted(diff([rng.choice(imgs) for _ in imgs]) for _ in range(n_boot))
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--seeds", nargs="*", default=[], help="optional extra seed prediction files")
    a = ap.parse_args()

    b, af = load(a.base), load(a.after)
    print("=== Probe (n=%d) ===" % len(b))
    print("%-12s %-10s %-10s %-10s %-10s" % ("config", "FP(answered)", "FP(all)", "TPR", "abstain"))
    for name, rows in [("baseline", b), ("adapted", af)]:
        print("%-12s %-10.4f %-10.4f %-10.4f %-10.4f"
              % (name, fp_cond(rows), fp_all(rows), tpr(rows), abst_rate(rows)))

    print("\nDrift (FP, answered): %+.4f points" % ((fp_cond(af) - fp_cond(b)) * 100))
    point, lo, hi = cluster_bootstrap(b, af)
    print("Cluster bootstrap over images: %+.4f, 95%% CI [%+.4f, %+.4f]" % (point, lo, hi))

    if a.seeds:
        vals = [fp_cond(load(s)) for s in a.seeds]
        print("\nSeeds: %s" % ", ".join("%.4f" % v for v in vals))
        print("mean %.4f  std %.4f" % (statistics.mean(vals), statistics.pstdev(vals)))

    # natural-ratio reweighting
    acc_b = 0.86 * tpr(b) + 0.14 * (1 - fp_cond(b))
    acc_a = 0.86 * tpr(af) + 0.14 * (1 - fp_cond(af))
    print("\nAccuracy reweighted to 86:14: %.4f -> %.4f (%+.4f points)" % (acc_b, acc_a, (acc_a - acc_b) * 100))

    # per construction
    print("\nBy negative construction (FP, answered):")
    for src in sorted({r["source"] for r in b if r["label"] == 0}):
        def f(rows):
            rs = [r for r in rows if r["label"] == 0 and r["source"] == src
                  and r["pred"] in ("present", "absent")]
            return sum(1 for r in rs if r["pred"] == "present") / len(rs)
        print("  %-24s %.4f -> %.4f  (%+.1f points)" % (src, f(b), f(af), (f(af) - f(b)) * 100))

    # per class
    print("\nBy class (FP, answered, n>=20):")
    rows = []
    for c in sorted({r["cls"] for r in b if r["label"] == 0}):
        def f(rows_, c=c):
            rs = [r for r in rows_ if r["label"] == 0 and r["cls"] == c
                  and r["pred"] in ("present", "absent")]
            return sum(1 for r in rs if r["pred"] == "present") / len(rs), len(rs)
        (x, n), (y, m) = f(b), f(af)
        if n >= 20 and m >= 20:
            rows.append((c, x, y, (y - x) * 100, n))
    for c, x, y, d, n in sorted(rows, key=lambda t: -t[3]):
        print("  %-26s %.3f -> %.3f  (%+.1f)  n=%d" % (c, x, y, d, n))
    up = sum(1 for _, _, _, d, _ in rows if d > 0)
    print("  classes rising: %d / %d" % (up, len(rows)))


if __name__ == "__main__":
    main()
