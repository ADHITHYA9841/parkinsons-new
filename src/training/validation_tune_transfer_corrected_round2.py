"""One more corrected no-augmentation transfer trial; validation uses inference mode."""
from __future__ import annotations
import json
from pathlib import Path
from src.training import four_model_subject_comparison_taowu as training
ROOT=training.ROOT;OUT=ROOT/"reports/evaluation/validation_tuning_corrected_transfer_round2"
PREVIOUS=ROOT/"reports/evaluation/validation_tuning_corrected_transfer/corrected_validation_search.json"
TRIAL={"name":"seed2031_lowdrop_noaug_corrected","seed":2031,"dropout":0.20,"weight_decay":0.0001,"rotation_degrees":0,"translation_fraction":0.0,"head_learning_rate":0.0003,"backbone_learning_rate":0.000008}
MODELS=("resnet18","efficientnet_b0")
def rank(r):
 m=r["validation_metrics"];return (float(m["balanced_accuracy"]),float(m["roc_auc"] or 0),-float(r["validation_loss"]))
def main():
 if OUT.exists():raise FileExistsError(str(OUT))
 OUT.mkdir(parents=True);prev=json.loads(PREVIOUS.read_text(encoding="utf-8"));manifest,rows,mhash=training.load_subjects()
 cand={n:[{"trial":c["trial"],"record":dict(c)}] for n,c in prev["selected_by_model"].items()}
 rid="four_model_validation_tuning_corrected_seed2031_lowdrop_noaug";training.MODELS=ROOT/"models"/rid;training.MODELS.mkdir(parents=True)
 settings=training.read_settings();settings.update({k:v for k,v in TRIAL.items() if k!="name"});settings["models"]=list(MODELS);settings["threads"]=2
 print("Starting corrected seed2031 transfer trial; test excluded.",flush=True)
 for n in MODELS:
  r=training.fit_one(n,settings,rows,mhash);r["checkpoint"]=(Path("models")/rid/n/"selected.pt").as_posix();cand[n].append({"trial":TRIAL["name"],"record":r})
 selected={}
 for n,items in cand.items():
  best=max(items,key=lambda x:rank(x["record"]));r=best["record"]
  selected[n]={"trial":best["trial"],"checkpoint":r["checkpoint"],"checkpoint_sha256":r["checkpoint_sha256"],"selected_epoch":r["selected_epoch"],"selected_stage":r["selected_stage"],"validation_metrics":r["validation_metrics"],"validation_loss":r["validation_loss"],"rank_rule":"validation balanced accuracy, then ROC-AUC, then lower cross-entropy; dropout disabled for validation"}
 result={"dataset":"Tao Wu cohort; participant-held-out split","manifest_sha256":mhash,"validation_subjects":8,"test_partition":"Not accessed.","transfer_validation_mode":"model.eval() including dropout head","selected_by_model":selected,"candidates":{n:[{"trial":x["trial"],"validation_metrics":x["record"]["validation_metrics"],"validation_loss":x["record"]["validation_loss"],"checkpoint":x["record"]["checkpoint"],"checkpoint_sha256":x["record"]["checkpoint_sha256"]} for x in items] for n,items in cand.items()}}
 (OUT/"corrected_validation_search.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(selected,indent=2),flush=True)
if __name__=="__main__":main()
