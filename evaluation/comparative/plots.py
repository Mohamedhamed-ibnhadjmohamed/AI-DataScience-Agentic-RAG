"""Tableaux et graphiques à partir des mesures et annotations réellement présentes."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIELDS = ("seconds","llm_calls","input_tokens","output_tokens","quality_0_to_2",
          "accuracy_0_to_2","relevance_0_to_2","hallucination_0_or_1","citation_0_to_2")

def summarize(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    groups = {"documents": [r for r in rows if r["category"]=="documents" and r["mode"] in ("classic","documents")],
              "sources_added": [r for r in rows if r["category"] in ("sql","web","multisource") and r["mode"] in ("classic","multi")]}
    summary = {}
    for group, selected in groups.items():
        stats = {}
        for mode in sorted({r["mode"] for r in selected}):
            subset = [r for r in selected if r["mode"]==mode]
            stats[mode] = {"n":len(subset), "errors":sum(r["status"] in ("error","blocked") for r in subset)}
            for field in FIELDS:
                values = [float(r[field]) for r in subset if r.get(field) not in ("",None)]
                stats[mode][field] = {"mean":mean(values) if values else None,"n":len(values)}
        summary[group] = stats
        for field in FIELDS:
            data = [(mode,s[field]["mean"]) for mode,s in stats.items() if s[field]["mean"] is not None]
            if data:
                fig,ax = plt.subplots(figsize=(6,4))
                ax.bar([m for m,v in data],[v for m,v in data],color=["#2979a3","#e28b45"][:len(data)])
                ax.set_title(group+" — "+field); ax.set_ylabel(field)
                fig.tight_layout(); fig.savefig(path.parent/f"{group}_{field}.png",dpi=140); plt.close(fig)
    (path.parent/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary

if __name__=="__main__":
    summarize(sys.argv[1])
