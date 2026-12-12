# Existence Judgment under Domain Adaptation in Remote Sensing VLMs

Code and probe release for the letter *"Domain Adaptation Degrades Existence Judgment in Remote Sensing Vision-Language Models"*.

The probe and the evaluation protocols in this repository are the ones used to produce every number in the paper. `scripts/analyze_results.py` regenerates all tables from the per-item prediction files shipped in `results/`.

---

## What this is

Remote sensing vision-language models are adapted to a target domain with instruction data generated from detection annotations. Those annotations record what is present and never what is absent, so a model trained on them can learn to answer "present" by default. This repository contains:

- a **balanced existence probe** of 3,292 questions (1,646 present, 1,646 absent) over VRSBench evaluation images, with two negative-sampling procedures;
- **three evaluation protocols**: multiple choice with randomized option order (primary), multiple choice with a fixed order, and open-ended yes/no;
- the **per-item predictions** of the baseline and the adapted Qwen2.5-VL-3B, which reproduce the headline result.

Headline numbers (open-source models, single RTX 4090D):

| Model | FP baseline | FP adapted | drift |
|---|---|---|---|
| Qwen2.5-VL-3B | 26.18% | 63.52% ± 3.12% (3 seeds) | +36.52 pts |
| Gemma-3-4B | 29.89% | 54.29% | +24.40 pts |

False positive rate is computed over absent objects that received a substantive answer; abstentions are reported separately.

---

## Repository layout

```
probe/
  probe_balanced.jsonl     3,292 questions; fields: image, question, answer, label, cls, template, source, pid
  probe_stats.json         counts by class, template and negative source
  PROBE_REPORT.md          how the probe was built and filtered
scripts/
  build_probe.py           rebuild the probe from VRSBench annotations
  eval_probe_shuf.py       multiple choice, randomized option order  (primary protocol)
  eval_probe_open.py       open-ended yes/no
  eval_probe_allperm.py    all six permutations of the three options
  eval_source_task.py      accuracy on the eight VRSBench question types
  finetune_lora.py         LoRA adaptation used in the paper
  analyze_results.py       regenerate every table and headline number
  compute_kappa.py         agreement between the probe labels and human annotations
results/
  shuf_base.json           per-item predictions, baseline Qwen2.5-VL-3B
  shuf_after.json          per-item predictions, adapted Qwen2.5-VL-3B (seed 42)
figures/
  grsl_fig1_dose.png
  grsl_fig2_perm.png
```

---

## Reproducing the headline numbers

No GPU is needed for this step: the prediction files are included.

```bash
python scripts/analyze_results.py \
    --base  results/shuf_base.json \
    --after results/shuf_after.json
```

Expected output includes:

```
baseline     0.2618     0.2533     0.7515     0.0210
adapted      0.6270     0.6209     0.9438     0.0079
Drift (FP, answered): +36.5224 points
Cluster bootstrap over images: +0.3652, 95% CI [+0.3377, +0.3913]
Accuracy reweighted to 86:14: 0.7497 -> 0.8639 (+11.4188 points)
```

The bootstrap resamples the 2,240 probe images rather than the 3,292 questions, because several questions share an image.

---

## Reproducing an evaluation from scratch

1. Download VRSBench (images and annotations) and arrange it as `data/VRSBench/` with `Images_val.zip` and `Annotations_val.zip`.
2. Evaluate a model on the probe:

```bash
python scripts/eval_probe_shuf.py \
    --probe    probe/probe_balanced.jsonl \
    --img-root data/VRSBench/images_val \
    --model    Qwen/Qwen2.5-VL-3B-Instruct \
    --out      results/my_run.json
```

3. For the open-ended and permutation protocols, swap in `eval_probe_open.py` and `eval_probe_allperm.py`. The latter takes `--limit` because it generates six outputs per question.

Environment used in the paper: `torch 2.8.0+cu128`, `transformers 4.57.1`, `peft 0.22.0`, `qwen-vl-utils`.

---

## Probe construction in brief

Starting from the 6,369 VRSBench "object existence" questions answered *yes*:

| step | remaining |
|---|---|
| affirmative questions of type `object existence` | 6,369 |
| keep existential predicates (`is/are there …`, `does the image contain …`) | 2,145 (33.7%) |
| drop questions naming a class absent from that image's annotation | 1,646 |

Negatives are generated two ways, 823 each, so that positive and negative questions share phrasing:

- **class substitution**: a positive question keeps its template and receives a class the image does not contain;
- **POPE-style polling**: a class drawn at random from those absent, asked with the fixed form `Is there a X in this image?`.

Probe images come from the VRSBench evaluation split; training uses the training split. The two image sets are disjoint: 2,240 probe images against 18,262 training images, intersection zero.

Human validation on 200 sampled questions: agreement 94.2% for negatives (81/86) and 64.8% for positives (57/88), Cohen's kappa 0.588. Negative labels are reliable, which is what the false positive rate rests on; positive labels carry noise, so true positive rate is treated as a secondary quantity.

---

## License

MIT for the code and the probe. VRSBench images and annotations are subject to their own license and are not redistributed here.

## Citation

```bibtex
@article{guo2026existence,
  author = {Guo, An and Zheng, Zhaowen and Zhang, Zhihao},
  title  = {Domain Adaptation Degrades Existence Judgment in Remote Sensing Vision-Language Models},
  year   = {2026}
}
```

## Contact

An Guo, Zhaowen Zheng and Zhihao Zhang, School of Mathematics and Systems Science, Guangdong Polytechnic Normal University. Issues and pull requests are welcome.
