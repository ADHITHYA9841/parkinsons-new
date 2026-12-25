"""Third validation-only tuning round; reuses earlier validation ranks and never opens test data."""
from __future__ import annotations
import json
from pathlib import Path
from src.training import four_model_subject_comparison_taowu as training
ROOT=training.ROOT
SEARCH_ID="validation_tuning_round3"
OUT=ROOT/"reports/evaluation"/SEARCH_ID
PREVIOUS=ROOT/"reports/evaluation/validation_tuning_round2/validation_search.json"
TRIAL={"name":"seed2029_dropout040_moderate_aug","seed":2029,"dropout":0.40,"weight_decay":0.0015,"rotation_degrees":5,"translation_fraction":0.03,"custom_learning_rate":0.00020,"head_learning_rate":0.0004,"backbone_learning_rate":0.000012}
def rank(record):
    m=record["validation_metrics"]
    return (float(m.get("balanced_accuracy",0)),float(m.get("roc_auc",0) or 0),-float(record["validation_loss"]))
def main():
    if OUT.exists(): raise FileExistsError(f"Search output exists: {OUT}")
    OUT.mkdir(parents=True)
    previous=json.loads(PREVIOUS.read_text(encoding="utf-8"))
    manifest,subjects,manifest_hash=training.load_subjects()
    candidates={name:[{"trial":"round2_best","record":dict(record)}] for name,record in previous["selected_by_model"].items()}
    run_id=f"four_model_{SEARCH_ID}_{TRIAL['name']}"
    training.MODELS=ROOT/"models"/run_id
    training.MODELS.mkdir(parents=True)
    settings=training.read_settings();settings.update({k:v for k,v in TRIAL.items() if k!="name"});settings["threads"]=2
    print(f"Starting {TRIAL['name']}; the test partition remains excluded.",flush=True)
    for name in settings["models"]:
        record=training.fit_one(name,settings,subjects,manifest_hash)
        record["checkpoint"]=(Path("models")/run_id/name/"selected.pt").as_posix()
        candidates[name].append({"trial":TRIAL["name"],"record":record})
    selected={}
    for name,items in candidates.items():
        best=max(items,key=lambda item:rank(item["record"]));record=best["record"]
        selected[name]={"trial":best["trial"],"checkpoint":record["checkpoint"],"checkpoint_sha256":record["checkpoint_sha256"],"selected_epoch":record["selected_epoch"],"selected_stage":record["selected_stage"],"validation_metrics":record["validation_metrics"],"validation_loss":record["validation_loss"],"rank_rule":"validation balanced accuracy, then ROC-AUC, then lower cross-entropy"}
    result={"dataset":"Tao Wu cohort; participant-held-out split","manifest_sha256":manifest_hash,"test_partition":"Not accessed in this tuning round because it has already been evaluated and reported.","validation_subjects":8,"trials_in_this_round":[TRIAL["name"]],"selected_by_model":selected,"candidates":{n:[{"trial":x["trial"],"validation_metrics":x["record"]["validation_metrics"],"validation_loss":x["record"]["validation_loss"],"checkpoint":x["record"]["checkpoint"],"checkpoint_sha256":x["record"]["checkpoint_sha256"]} for x in xs] for n,xs in candidates.items()}}
    (OUT/"validation_search.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected_by_model":selected,"test_partition":result["test_partition"]},indent=2),flush=True)
if __name__=="__main__": main()
