"""Corrected transfer-learning validation search; dropout is disabled for all validation scoring."""
from __future__ import annotations
import json
from pathlib import Path
import torch
from src.training import four_model_subject_comparison_taowu as training
from src.models.cnn import build_model
ROOT=training.ROOT
OUT=ROOT/"reports/evaluation/validation_tuning_corrected_transfer"
MODELS=("resnet18","efficientnet_b0")
TRIALS=[
 {"name":"seed2032_transfer_standard","seed":2032,"dropout":0.30,"weight_decay":0.001,"rotation_degrees":4,"translation_fraction":0.025,"head_learning_rate":0.0005,"backbone_learning_rate":0.000015},
 {"name":"seed2033_transfer_moderate","seed":2033,"dropout":0.40,"weight_decay":0.002,"rotation_degrees":3,"translation_fraction":0.015,"head_learning_rate":0.0004,"backbone_learning_rate":0.000012},
]
def rank(record):
 m=record["validation_metrics"]
 return (float(m.get("balanced_accuracy",0)),float(m.get("roc_auc",0) or 0),-float(record["validation_loss"]))
def current_candidate(name,rows):
 reg=json.loads((ROOT/"configs/model_selection.json").read_text(encoding="utf-8"))["models"][name]
 path=ROOT/reg["checkpoint"];ck=torch.load(path,map_location="cpu",weights_only=True)
 model=build_model(ck["config"],initialize_pretrained=False);model.load_state_dict(ck["model_state_dict"])
 val=[r for r in rows if r["split"]=="validation"]
 y,p,loss=training.evaluate(model,val,name,4);metrics=training.complete_metrics(y,p)
 return {"checkpoint":reg["checkpoint"],"checkpoint_sha256":reg["checkpoint_sha256"],"selected_epoch":reg.get("selected_epoch"),"selected_stage":reg.get("selected_stage"),"validation_metrics":metrics,"validation_loss":loss}
def main():
 if OUT.exists(): raise FileExistsError(f"Search output exists: {OUT}")
 OUT.mkdir(parents=True); manifest,rows,manifest_hash=training.load_subjects()
 candidates={n:[{"trial":"current_active_recomputed_in_eval_mode","record":current_candidate(n,rows)}] for n in MODELS}
 for trial in TRIALS:
  run_id=f"four_model_validation_tuning_corrected_{trial['name']}";training.MODELS=ROOT/"models"/run_id;training.MODELS.mkdir(parents=True)
  settings=training.read_settings();settings.update({k:v for k,v in trial.items() if k!="name"});settings["models"]=list(MODELS);settings["threads"]=2
  print(f"Corrected transfer trial: {trial['name']}; no test use.",flush=True)
  for name in MODELS:
   record=training.fit_one(name,settings,rows,manifest_hash);record["checkpoint"]=(Path("models")/run_id/name/"selected.pt").as_posix()
   candidates[name].append({"trial":trial["name"],"record":record})
 selected={}
 for name,items in candidates.items():
  best=max(items,key=lambda item:rank(item["record"]));r=best["record"]
  selected[name]={"trial":best["trial"],"checkpoint":r["checkpoint"],"checkpoint_sha256":r["checkpoint_sha256"],"selected_epoch":r["selected_epoch"],"selected_stage":r["selected_stage"],"validation_metrics":r["validation_metrics"],"validation_loss":r["validation_loss"],"rank_rule":"validation balanced accuracy, then ROC-AUC, then lower cross-entropy; validation run in inference mode"}
 result={"dataset":"Tao Wu cohort; participant-held-out split","manifest_sha256":manifest_hash,"validation_subjects":8,"test_partition":"Not accessed; the held-out test set was previously evaluated and is excluded from tuning.","transfer_validation_mode":"model.eval() including dropout head; deterministic inference scoring","trials":[t["name"] for t in TRIALS],"selected_by_model":selected,"candidates":{n:[{"trial":x["trial"],"validation_metrics":x["record"]["validation_metrics"],"validation_loss":x["record"]["validation_loss"],"checkpoint":x["record"]["checkpoint"],"checkpoint_sha256":x["record"]["checkpoint_sha256"]} for x in items] for n,items in candidates.items()}}
 (OUT/"corrected_validation_search.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(selected,indent=2),flush=True)
if __name__=="__main__":main()
