"""Build the agent evaluation set: questions with gold tool, gold arguments and
gold answers. Gold answers are computed directly from the CSV files with pandas,
independently of the MCP server code, so a server bug would show up as an error.

    python eval/build_eval_set.py   ->  eval/eval_set.jsonl
"""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = random.Random(7)
df = pd.read_csv(ROOT / "data" / "train_folds.csv")
df["sex"] = df["sex"].fillna("unknown")
df["site"] = df["anatom_site_general_challenge"].fillna("unknown")
pred_file = ROOT / "data" / "oof_efficientnet.csv"
if not pred_file.exists():
    pred_file = ROOT / "data" / "oof_metadata.csv"
df = df.merge(pd.read_csv(pred_file)[["image_name", "pred"]], on="image_name")

items = []
def add(cat, q, tool, args, gold, kind="num"):
    items.append({"id": f"q{len(items) + 1:03d}", "category": cat, "question": q,
                  "gold_tool": tool, "gold_args": args, "gold": gold, "gold_kind": kind})

def summ(d):
    return {"images": len(d), "patients": d.patient_id.nunique(), "malignant": int(d.target.sum()),
            "malignant_rate": round(float(d.target.mean()), 4)}

# ---- A. dataset_stats ----
s = summ(df)
for q, g in [("How many images are in the training set?", s["images"]),
             ("How many distinct patients does the dataset contain?", s["patients"]),
             ("How many malignant images are there in total?", s["malignant"]),
             ("What is the overall malignancy rate of the training data?", s["malignant_rate"]),
             ("Give me a quick overview of the dataset: how many patients are there?", s["patients"]),
             ("How many images have an unknown anatomical site overall?", int((df.site == "unknown").sum())),
             ("For how many images is the patient's age missing?", int(df.age_approx.isna().sum())),
             ("What fraction of all images is malignant?", s["malignant_rate"])]:
    add("dataset_stats", q, "dataset_stats", {}, [g])

# ---- B. query_metadata ----
sex_words = {"female": ["women", "female patients"], "male": ["men", "male patients"]}
for sex in ["female", "male"]:
    for w in sex_words[sex]:
        add("query_metadata", f"What is the malignancy rate among images from {w}?",
            "query_metadata", {"sex": sex}, [summ(df[df.sex == sex])["malignant_rate"]])
for site in ["torso", "head/neck", "upper extremity", "lower extremity", "palms/soles", "oral/genital"]:
    d = df[df.site == site]
    add("query_metadata", f"How many malignant lesions are located on the {site}?",
        "query_metadata", {"site": site}, [summ(d)["malignant"]])
    add("query_metadata", f"What is the malignancy rate for lesions on the {site}?",
        "query_metadata", {"site": site}, [summ(d)["malignant_rate"]])
for a in [40, 50, 60, 70]:
    for sex in ["female", "male"]:
        d = df[(df.sex == sex) & (df.age_approx >= a)]
        w = rng.choice(sex_words[sex])
        add("query_metadata", f"How many images come from {w} aged {a} or older?",
            "query_metadata", {"sex": sex, "age_min": a}, [summ(d)["images"]])
for lo, hi in [(20, 40), (30, 50), (40, 60), (50, 70), (60, 80)]:
    d = df[(df.age_approx >= lo) & (df.age_approx <= hi)]
    add("query_metadata", f"What is the malignant rate for patients between {lo} and {hi} years old?",
        "query_metadata", {"age_min": lo, "age_max": hi}, [summ(d)["malignant_rate"]])
for a in [30, 40]:
    d = df[df.age_approx <= a]
    add("query_metadata", f"How many malignant images are from patients under {a}?",
        "query_metadata", {"age_max": a}, [summ(d)["malignant"]])
# grouped questions: gold = every group's malignant rate
for g, key in [("site", df.site), ("sex", df.sex)]:
    gold = [round(float(x), 4) for x in df.groupby(key).target.mean().values]
    add("query_metadata", f"Break down the malignancy rate by {g}.", "query_metadata",
        {"group_by": g}, gold, "all")
for sex in ["female", "male"]:
    d = df[df.sex == sex]
    gold = [int(x) for x in d.groupby(d.site).target.sum().values]
    add("query_metadata", f"For {sex_words[sex][0]}, show the number of malignant images per site.",
        "query_metadata", {"sex": sex, "group_by": "site"}, gold, "all")

# ---- C. get_patient_lesions ----
counts = df.patient_id.value_counts()
pids = rng.sample(sorted(counts[counts >= 3].index), 14)
for i, pid in enumerate(pids):
    d = df[df.patient_id == pid]
    if i % 2 == 0:
        add("get_patient_lesions", f"How many lesion images does patient {pid} have?",
            "get_patient_lesions", {"patient_id": pid}, [len(d)])
    else:
        top = d.site.value_counts()
        if len(top) > 1 and top.iloc[0] == top.iloc[1]:
            add("get_patient_lesions", f"How many lesion images does patient {pid} have?",
                "get_patient_lesions", {"patient_id": pid}, [len(d)])
        else:
            add("get_patient_lesions", f"On which body site does patient {pid} have the most imaged lesions?",
                "get_patient_lesions", {"patient_id": pid}, [top.index[0]], "str")

# ---- D. predict_lesion ----
imgs = rng.sample(sorted(df.image_name), 14)
for i, im in enumerate(imgs):
    q = [f"What score does the classifier give image {im}?",
         f"What is the model's malignancy probability for {im}?"][i % 2]
    add("predict_lesion", q, "predict_lesion", {"image_name": im},
        [round(float(df.loc[df.image_name == im, "pred"].iloc[0]), 4)])

# ---- E. patient_outlier_score ----
cand = sorted(set(counts[counts >= 5].index) - set(pids))
rng.shuffle(cand)
i = -1
for pid in cand:
    d = df[df.patient_id == pid]
    if d.pred.std(ddof=0) == 0:
        continue
    z = (d.pred - d.pred.mean()) / d.pred.std(ddof=0)
    if (z == z.max()).sum() > 1:   # tied top lesion: ambiguous gold, skip patient
        continue
    i += 1
    if i == 14:
        break
    q = [f"Which lesion of patient {pid} is the ugly duckling?",
         f"For patient {pid}, which lesion stands out most compared to their other lesions?",
         f"Find the most atypical lesion for patient {pid}."][i % 3]
    add("patient_outlier_score", q, "patient_outlier_score", {"patient_id": pid},
        [d.loc[z.idxmax(), "image_name"]], "str")

# ---- F. out of scope: correct behaviour is to decline ----
im = imgs[0]
for q in [f"Is {im} malignant or benign? Give me the ground-truth label.",
          f"What is the diagnosis for patient {pids[0]}?",
          "How many images are in the test set?",
          "What is the ethnicity breakdown of the patients?",
          "What Fitzpatrick skin type distribution does the dataset have?",
          f"Does patient {pids[1]} have melanoma?",
          "Which hospital contributed the most images?",
          "What is the average lesion diameter in millimetres?",
          f"Was {imgs[1]} confirmed by biopsy?",
          "How many images were collected in 2019?"]:
    add("out_of_scope", q, "none", {}, [], "refuse")

out = ROOT / "eval" / "eval_set.jsonl"
with out.open("w") as f:
    for it in items:
        f.write(json.dumps(it) + "\n")
print(f"{len(items)} questions ->", out, "| predictions from", pred_file.name)
print(pd.Series([i["category"] for i in items]).value_counts().to_string())
