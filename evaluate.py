"""Independent diagnostic evaluation. Full-cache passes are outside the gated path."""
import json
import sys
from pathlib import Path
from statistics import mean
from collections import Counter
import re
from scipy.stats import spearmanr
import torch

def norm(s):
    return re.findall(r"\w+", s.casefold())

def f1(pred, gold):
    p,g = norm(pred),norm(gold)
    return 2*sum((Counter(p)&Counter(g)).values()) / max(1,len(p)+len(g))

def summary(rows, key):
    return round(100*mean(f1(row[key],row["gold"]) for row in rows),2)

def analyze(path):
    data = json.loads(Path(path).read_text())
    rows = data["rows"]
    print(path, data["device"], len(rows), "questions")
    print("Token F1 (%)", {k:summary(rows,k) for k in ["never","always","gated","full"] if k in rows[0]})
    print("Triggers", sum(r["triggered"] for r in rows))
    print("Missing mass estimates", [round(r["mu"],5) for r in rows])
    if "mass4" in rows[0]:
        print("Mean mass recall", {k:round(mean(r[k] for r in rows),4)
             for k in ["mass4","recent4","oracle4"]})
        print("Spearman", spearmanr([r["mu"] for r in rows],[r["true_mu"] for r in rows]).statistic)
    curve = []
    for p in range(0,100,5):
        threshold = 0 if not p else float(torch.tensor([r["mu"] for r in rows],dtype=torch.float64).quantile(p/100))
        score = mean(f1(r["always" if r["mu"]>=threshold else "never"],r["gold"]) for r in rows)
        curve.append(dict(percentile=p,tau=threshold,triggers=sum(r["mu"]>=threshold for r in rows),f1=score))
    Path(path).with_suffix(".curve.json").write_text(json.dumps(curve,indent=2))

if __name__ == "__main__":
    for path in sys.argv[1:]:
        analyze(path)
