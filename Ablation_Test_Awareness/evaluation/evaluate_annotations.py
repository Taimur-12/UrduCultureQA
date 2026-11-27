import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score
from pathlib import Path

ANNOTATION_DIR = Path("../annotation_sheets")

A_FILE = ANNOTATION_DIR / "annotated_A.csv"
B_FILE = ANNOTATION_DIR / "annotated_B.csv"

print("Loading annotations...")

df_a = pd.read_csv(A_FILE)
df_b = pd.read_csv(B_FILE)

if len(df_a) != len(df_b):
    raise ValueError("Annotator files have different number of rows")


df_a = df_a.sort_values(["questionid","hidden_shot"]).reset_index(drop=True)
df_b = df_b.sort_values(["questionid","hidden_shot"]).reset_index(drop=True)

metrics = ["cultural_score", "logic_score", "language_score"]

print("\n==============================")
print("INTER-ANNOTATOR AGREEMENT")
print("==============================")

for m in metrics:

    a = pd.to_numeric(df_a[m], errors="coerce")
    b = pd.to_numeric(df_b[m], errors="coerce")

    kappa = cohen_kappa_score(a, b)
    print(f"{m} κ =", round(kappa,3))

print("\n==============================")
print("AVERAGE SCORES (ANNOTATORS)")
print("==============================")

for m in metrics:

    mean_a = pd.to_numeric(df_a[m], errors="coerce").mean()
    mean_b = pd.to_numeric(df_b[m], errors="coerce").mean()

    print(f"{m}:")
    print("  annotator A =", round(mean_a,3))
    print("  annotator B =", round(mean_b,3))


df = df_a.copy()

for m in metrics:
    df[m] = (
        pd.to_numeric(df_a[m], errors="coerce")
        + pd.to_numeric(df_b[m], errors="coerce")
    ) / 2

df["total_score"] = df[metrics].sum(axis=1)

print("\n==================================")
print("ABLATION RESULTS (AWARENESS QUESTIONS)")
print("==================================")

shot_results = df.groupby("hidden_shot")[metrics + ["total_score"]].mean()

shot_order = ["0shot","3shot","5shot","7shot","10shot"]
shot_results = shot_results.loc[shot_order]

print(shot_results)

shot_results.to_csv("shot_results.csv")

plt.figure(figsize=(6,4))

shots = shot_results.index
scores = shot_results["total_score"]

plt.plot(shots, scores, marker="o")

plt.xlabel("Prompt Shot Level")
plt.ylabel("Average Total Score")
plt.title("Prompt Shot Ablation Study")

plt.grid(True)
plt.tight_layout()

plt.savefig("ablation_plot.png")
plt.savefig("ablation_awareness.pdf", bbox_inches='tight')

plt.show()

print("\nResults saved:")
print("shot_results.csv")
print("ablation_plot.png")