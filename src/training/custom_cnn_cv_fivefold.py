from __future__ import annotations
import json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from src.training import custom_cnn_cv_search as base
OUT=ROOT/'reports/evaluation/custom_cnn_cv_v2'; MODELS=ROOT/'models/custom_cnn_cv_v2'
SEED=73; FOLDS=5

def make_five_folds(rows):
 groups=defaultdict(list)
 for row in rows: groups[(row['source'],row['label'])].append(row)
 assignments=[[] for _ in range(FOLDS)]; rng=random.Random(SEED)
 for key in sorted(groups):
  items=sorted(groups[key],key=lambda r:r['subject']); rng.shuffle(items); offset=rng.randrange(FOLDS)
  for i,row in enumerate(items): assignments[(i+offset)%FOLDS].append(row)
 return [(sorted([r for i,part in enumerate(assignments) if i!=fold for r in part],key=lambda r:(r['source'],r['subject'])), sorted(assignments[fold],key=lambda r:(r['source'],r['subject']))) for fold in range(FOLDS)]

def main():
 if OUT.exists() or MODELS.exists(): raise FileExistsError('v2 output already exists')
 OUT.mkdir(parents=True); MODELS.mkdir(parents=True); torch.set_num_threads(2)
 base.OUT=OUT; base.MODEL_DIR=MODELS; base.SEED=SEED; base.MAX_EPOCHS=16; base.PATIENCE=4
 manifest,rows=base.read_rows(); folds=make_five_folds(rows)
 hp={'channels':[32,64,128],'dense':128,'dropout':.45,'lr':.00025,'weight_decay':.001,'degrees':4,'translation':.025}
 r=base.train_candidate('adaptive_base_5fold',hp,folds)
 result={'dataset':'NYU+NTUA patient-level cohort','training_pool_subjects':len(rows),'folds':FOLDS,'seed':SEED,'strategy':'5-fold source-and-diagnosis-stratified subject CV; fixed adaptive_base configuration selected in prior search; no test evaluation','mean_fold_balanced_accuracy':r['mean_fold_balanced_accuracy'],'mean_fold_roc_auc':r['mean_fold_roc_auc'],'out_of_fold_metrics':r['out_of_fold_metrics'],'folds_detail':r['folds'],'oof_predictions':r['oof_predictions'],'note':'This uses the same 78 subjects and is an exploratory resampling check, not an independent cohort or external validation.'}
 (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); (OUT/'candidate_details.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in result.items() if k!='oof_predictions'},indent=2),flush=True)
if __name__=='__main__': main()
