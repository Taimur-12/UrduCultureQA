import json
import pandas as pd
from pathlib import Path


OUTPUT_DIR = Path("../outputs")
SAVE_DIR = Path("../annotation_sheets")

SAVE_DIR.mkdir(exist_ok=True)

shots = ["0shot", "3shot", "5shot", "7shot", "10shot"]

# --------------------------------
# Load all outputs
# --------------------------------

rows = []

for shot in shots:

    file_path = OUTPUT_DIR / f"{shot}.json"

    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)

    for q in data:

        rows.append({
            "questionid": q["questionid"],
            "shot": shot,
            "original": q["original"]["adapted_Roman_Urdu"],
            "counterfactual": q["counterfactual"]["adapted_Roman_Urdu"],
            "confounder": q["confounder"]["adapted_Roman_Urdu"]
        })

df = pd.DataFrame(rows)

# --------------------------------
# Blind evaluation setup
# --------------------------------

df["hidden_shot"] = df["shot"]

df = df.drop(columns=["shot"])

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# annotation columns
df["cultural_score"] = ""
df["logic_score"] = ""
df["language_score"] = ""

# reordering columns so hidden_shot is last
df = df[
    [
        "questionid",
        "original",
        "counterfactual",
        "confounder",
        "cultural_score",
        "logic_score",
        "language_score",
        "hidden_shot"
    ]
]

# --------------------------------
# Creating two identical sheets
# --------------------------------

annotator_A = df.copy()
annotator_B = df.copy()

annotator_A.to_csv(SAVE_DIR / "annotator_A.csv", index=False)
annotator_B.to_csv(SAVE_DIR / "annotator_B.csv", index=False)

print("Annotation sheets created:")
print("annotation_sheets/annotator_A.csv")
print("annotation_sheets/annotator_B.csv")