"""Further validation-only tuning for the four MRI classifiers."""
from __future__ import annotations
import json
from pathlib import Path
from src.training import four_model_subject_comparison_taowu as training
ROOT=training.ROOT
SEARCH_ID="validation_tuning_round4"
OUT=ROOT/"reports/evaluation"/SEARCH_ID
PREVIOUS=ROOT/"reports/evaluation/validation_tuning_round3/validation_search.json"
TRIALS=[
 {"name":"seed2030_lowdrop_lightaug","seed":2030,"dropout":0.25,"weight_decay":0.0005,"rotation_degrees":2,"translation_fraction":0.01,"custom_learning_rate":0.00020,"head_learning_rate":0.0004,"backbone_learning_rate":0.000010},
 {"name":"seed2031_lowdrop_noaug","seed":2031,"dropout":0.20,"weight_decay":0.0001,"rotation_degrees":0,"translation_fraction":0.0,"custom_learning_rate":0.00015,"head_learning_rate":0.0003,"backbone_learning_rate":0.000008},
]
def rank(record):
 m=record["validation_metrics"]
 return (float(m.get("balanced_accuracy",0)),float(m.get("roc_auc",0) or 0),-float(record["validation_loss"]))
def main():
 if OUT.exists(): raise FileExistsError(f"Search output exists: {OUT}")
 OUT.mkdir(parents=True)
 previous=json.loads(PREVIOUS.read_text(encoding="utf-8"));manifest,subjects,manifest_hash=training.load_subjects()
 candidates={n:[{"trial":c["trial"],"record":dict(c)}] for n,c in previous["selected_by_model"].items()}
 for trial in TRIALS:
  run_id=f"four_model_{SEARCH_ID}_{trial['name']}";training.MODELS=ROOT/"models"/run_id;training.MODELS.mkdir(parents=True)
  settings=training.read_settings();settings.update({k:v for k,v in trial.items() if k!="name"});settings["threads"]=2
  print(f"Starting {trial['name']}; test participants remain excluded.",flush=True)
  for name in settings["models"]:
   record=training.fit_one(name,settings,subjects,manifest_hash);record["checkpoint"]=(Path("models")/run_id/name/"selected.pt").as_posix()
   candidates[name].append({"trial":trial["name"],"record":record})
 selected={}
 for name,items in candidates.items():
  best=max(items,key=lambda item:rank(item["record"]));record=best["record"]
  selected[name]={"trial":best["trial"],"checkpoint":record["checkpoint"],"checkpoint_sha256":record["checkpoint_sha256"],"selected_epoch":record["selected_epoch"],"selected_stage":record["selected_stage"],"validation_metrics":record["validation_metrics"],"validation_loss":record["validation_loss"],"rank_rule":"validation balanced accuracy, then ROC-AUC, then lower cross-entropy"}
 result={"dataset":"Tao Wu cohort; participant-held-out split","manifest_sha256":manifest_hash,"test_partition":"Not accessed; previously evaluated and not used in tuning.","validation_subjects":8,"trials_in_this_round":[t["name"] for t in TRIALS],"selected_by_model":selected,"candidates":{n:[{"trial":x["trial"],"validation_metrics":x["record"]["validation_metrics"],"validation_loss":x["record"]["validation_loss"],"checkpoint":x["record"]["checkpoint"],"checkpoint_sha256":x["record"]["checkpoint_sha256"]} for x in xs] for n,xs in candidates.items()}}
 (OUT/"validation_search.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(selected,indent=2),flush=True)
if __name__=="__main__":main()
