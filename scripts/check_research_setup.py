#!/usr/bin/env python3
"""Report the local inputs needed for the ASSISTments research runs."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def state(path): return "PRESENT" if path.exists() else "MISSING"
def main():
    groups = [
        ("Raw input", {
            "Skill Builder raw CSV": ROOT / "data/assistment_2009/skill_builder_data_corrected_collapsed.csv",
            "Non-Skill Builder raw CSV": ROOT / "data/assistment_2009/non_skill_builder_data_new.csv",
        }),
        ("Prepared input", {
            "Skill Builder prepared events": ROOT / "results/assist2009_phase2a/events.csv",
            "Skill Builder split manifest": ROOT / "results/assist2009_phase2a/split_manifest.json",
            "Skill Builder skill mapping": ROOT / "results/assist2009_phase2a/skill_mapping.json",
            "Non-Skill Builder prepared events": ROOT / "results/assist2009_non_skill/events.csv",
            "Non-Skill Builder split manifest": ROOT / "results/assist2009_non_skill/split_manifest.json",
            "Non-Skill Builder skill mapping": ROOT / "results/assist2009_non_skill/skill_mapping.json",
        }),
        ("Feature input", {
            "Skill Builder feature train": ROOT / "feature_experiments/outputs/train.csv.gz",
            "Skill Builder feature validation": ROOT / "feature_experiments/outputs/validation.csv.gz",
            "Skill Builder feature test": ROOT / "feature_experiments/outputs/test.csv.gz",
            "Feature contract": ROOT / "feature_experiments/outputs/FEATURE_GROUPS.json",
            "Feature preprocessing": ROOT / "feature_experiments/outputs/train_preprocessing.json",
        }),
        ("Historical artifact", {
            "Phase 4 review archive": ROOT / "EduBrain_Phase4_Review.zip",
            "Phase 4 output": ROOT / "feature_experiments/phase4/outputs",
            "Phase 2 results": ROOT / "feature_experiments/phase2/results",
            "Phase 3 manifest": ROOT / "feature_experiments/phase3/ANALYSIS_MANIFEST.json",
            "Phase 3 validation": ROOT / "feature_experiments/phase3/VALIDATION_STATUS.json",
            "Phase 5 output": ROOT / "feature_experiments/phase5/outputs",
        }),
    ]
    missing = []
    print(f"Repository: {ROOT}")
    for title, items in groups:
        print(f"\n[{title}]")
        for label, path in items.items():
            value = state(path)
            print(f"{value:9} {label}: {path.relative_to(ROOT)}")
            if value == "MISSING": missing.append((title, label))
    print("\n[Interpretation]")
    if not missing:
        print("The selected paths are present. This is not a complete dependency or checksum check.")
        print("Run the phase validator before using the results.")
    else:
        print(f"Missing entries: {len(missing)}")
        print("A clone with only source code can run smoke tests and read reports.")
        print("Exact historical reproduction needs the missing raw, prepared or artifact files.")
        print("The historical runners require additional manifests and artifacts. See docs/RESEARCH_REPRODUCTION.md.")
if __name__ == "__main__": main()
