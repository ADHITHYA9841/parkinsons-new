"""Run validation-only subject-level tuning trials without reopening the test partition."""
from __future__ import annotations
import json
from pathlib import Path
from src.training import four_model_subject_comparison_taowu as training

ROOT=training.ROOT
SEARCH_ID="validation_tuning_round2"
OUT=ROOT/"reports/evaluation"/SEARCH_ID
BASE=ROOT/"configs/model_selection.json"
TRIALS=[
    {"name":"seed2027_dropout030","seed":2027,"dropout":0.30,"weight_decay":0.001,"rotation_degrees":4,"translation_fraction":0.025,"custom_learning_rate":0.00025,"head_learning_rate":0.0005,"backbone_learning_rate":0.000015},
    {"name":"seed2028_dropout055_augmented","seed":2028,"dropout":0.55,"weight_decay":0.003,"rotation_degrees":6,"translation_fraction":0.035,"custom_learning_rate":0.00015,"head_learning_rate":0.0003,"backbone_learning_rate":0.000010},
]

def rank(record):
    m=record["validation_metrics"]
    return (float(m.get("balanced_accuracy",0)),float(m.get("roc_auc",0) or 0),-float(record["validation_loss"]))

def main():
    if OUT.exists(): raise FileExistsError(f"Search output exists: {OUT}")
    OUT.mkdir(parents=True)
    base=json.loads(BASE.read_text(encoding="utf-8"))
    manifest,subjects,manifest_hash=training.load_subjects()
    candidates={name:[{"trial":"previous_final","record":dict(record)}] for name,record in base["models"].items()}
    for trial in TRIALS:
        run_id=f"four_model_{SEARCH_ID}_{trial['name']}"
        training.MODELS=ROOT/"models"/run_id
        training.MODELS.mkdir(parents=True)
        settings=training.read_settings()
        settings.update({k:v for k,v in trial.items() if k!="name"})
        settings["threads"]=2
        print(f"Starting {trial['name']}; no test participants will be evaluated.",flush=True)
        for name in settings["models"]:
            record=training.fit_one(name,settings,subjects,manifest_hash)
            record["checkpoint"]=(Path("models")/run_id/name/"selected.pt").as_posix()
            candidates[name].append({"trial":trial["name"],"record":record})
    selected={}
    for name,items in candidates.items():
        best=max(items,key=lambda item:rank(item["record"]))
        record=best["record"]
        selected[name]={"trial":best["trial"],"checkpoint":record["checkpoint"],"checkpoint_sha256":record["checkpoint_sha256"],"selected_epoch":record["selected_epoch"],"selected_stage":record["selected_stage"],"validation_metrics":record["validation_metrics"],"validation_loss":record["validation_loss"],"rank_rule":"validation balanced accuracy, then ROC-AUC, then lower cross-entropy"}
    result={"dataset":"Tao Wu cohort; participant-held-out split","manifest_sha256":manifest_hash,"test_partition":"Not accessed in this tuning round because it has already been evaluated and reported.","validation_subjects":8,"trials":[t["name"] for t in TRIALS],"selected_by_model":selected,"candidates":{n:[{"trial":x["trial"],"validation_metrics":x["record"]["validation_metrics"],"validation_loss":x["record"]["validation_loss"],"checkpoint":x["record"]["checkpoint"],"checkpoint_sha256":x["record"]["checkpoint_sha256"]} for x in xs] for n,xs in candidates.items()}}
    (OUT/"validation_search.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected_by_model":selected,"test_partition":result["test_partition"]},indent=2),flush=True)

if __name__=="__main__": main()
