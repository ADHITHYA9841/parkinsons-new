"""Patient-grouped CV search for improving the Custom CNN without test tuning."""
from __future__ import annotations
import json, random, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data.dataset import file_sha256
from src.evaluation.metrics import classification_metrics
from src.models.cnn import build_model

DATA=ROOT/'data/external/research_cohorts/processed'
OUT=ROOT/'reports/evaluation/custom_cnn_cv_v1'
MODEL_DIR=ROOT/'models/custom_cnn_cv_v1'
SEED=43;FOLDS=3;BATCH_SUBJECTS=4;MAX_EPOCHS=16;PATIENCE=4

CANDIDATES={
 'adaptive_base':{'channels':[32,64,128],'dense':128,'dropout':.45,'lr':.00025,'weight_decay':.001,'degrees':4,'translation':.025},
 'compact_regularized':{'channels':[16,32,64],'dense':64,'dropout':.55,'lr':.00030,'weight_decay':.005,'degrees':5,'translation':.03},
 'wide_regularized_aug':{'channels':[32,64,128],'dense':128,'dropout':.60,'lr':.00015,'weight_decay':.01,'degrees':6,'translation':.04},
}

def read_rows():
 manifest=json.loads((DATA/'split_manifest.json').read_text(encoding='utf-8'));rows=[]
 for r in manifest['subjects']:
  if r['split']=='test':continue
  if file_sha256(Path(r['path']))!=r['sha256']:raise ValueError(f"Prepared data hash mismatch: {r['path']}")
  with np.load(r['path']) as z:image=z['images'].copy()
  rows.append({**r,'images':torch.from_numpy(image).float().div_(255).unsqueeze(1)})
 return manifest,rows

def make_folds(rows):
 groups=defaultdict(list)
 for row in rows:groups[(row['source'],row['label'])].append(row)
 assignments=[[] for _ in range(FOLDS)]
 rng=random.Random(SEED)
 for key in sorted(groups):
  items=sorted(groups[key],key=lambda r:r['subject']);rng.shuffle(items)
  offset=rng.randrange(FOLDS)
  for i,row in enumerate(items):assignments[(i+offset)%FOLDS].append(row)
 return [(sorted([r for i,part in enumerate(assignments) if i!=fold for r in part],key=lambda r:(r['source'],r['subject'])),
          sorted(assignments[fold],key=lambda r:(r['source'],r['subject']))) for fold in range(FOLDS)]

def tensors(rows):
 x=torch.stack([r['images'] for r in rows]);return (x-.5)/.5,torch.tensor([r['label'] for r in rows],dtype=torch.long)

def augment(x,rng,degrees,translation):
 angles=torch.tensor([rng.uniform(-degrees,degrees) for _ in x])*np.pi/180;theta=torch.zeros(len(x),2,3)
 theta[:,0,0],theta[:,0,1]=angles.cos(),-angles.sin();theta[:,1,0],theta[:,1,1]=angles.sin(),angles.cos()
 for i in range(len(x)):theta[i,0,2]=rng.uniform(-2*translation,2*translation);theta[i,1,2]=rng.uniform(-2*translation,2*translation)
 grid=F.affine_grid(theta,x.shape,align_corners=False);return F.grid_sample(x,grid,mode='bilinear',padding_mode='zeros',align_corners=False)

def metrics(y,p):
 m=classification_metrics(np.asarray(y),np.asarray(p));m['balanced_accuracy']=(m['sensitivity']+m['specificity'])/2;return m

def eval_model(model,rows,batch=4):
 model.eval();ys=[];ps=[];losses=[]
 with torch.no_grad():
  for start in range(0,len(rows),batch):
   part=rows[start:start+batch];x,y=tensors(part);logits=model(x.flatten(0,1)).reshape(len(part),5,2).mean(1)
   losses.append(float(F.cross_entropy(logits,y)));ys.extend(y.tolist());ps.extend(logits.softmax(1)[:,1].tolist())
 return np.asarray(ys),np.asarray(ps),float(np.mean(losses))

def train_candidate(name,hp,folds):
 out=MODEL_DIR/name;out.mkdir(parents=True,exist_ok=False);fold_records=[];oof=[];histories=[]
 for fold,(train,val) in enumerate(folds,1):
  seed=SEED+fold;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=random.Random(seed)
  config={'model':{'name':'custom_cnn','input_channels':1,'num_classes':2,'dropout':hp['dropout'],'architecture':{'conv_channels':hp['channels'],'dense_units':hp['dense'],'pooling':'adaptive'}},
          'preprocessing':{'image_size':[128,128],'grayscale':True,'normalize':'minmax','input_normalization':'symmetric'},'inference':{'threshold':.5,'uncertainty_margin':.1}}
  model=build_model(config);optimizer=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay'])
  counts=torch.bincount(torch.tensor([r['label'] for r in train]),minlength=2).float();criterion=torch.nn.CrossEntropyLoss(weight=len(train)/(2*counts))
  best_rank=None;best_epoch=1;best_state=None;stale=0;history=[]
  for epoch in range(1,MAX_EPOCHS+1):
   model.train();order=np.random.permutation(len(train));total=0.;seen=0
   for start in range(0,len(order),BATCH_SUBJECTS):
    part=[train[i] for i in order[start:start+BATCH_SUBJECTS]];x,y=tensors(part);x=augment(x.flatten(0,1),rng,hp['degrees'],hp['translation']);logits=model(x).reshape(len(part),5,2).mean(1)
    target=torch.tensor([r['label'] for r in part],dtype=torch.long);loss=criterion(logits,target);optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);optimizer.step();total+=float(loss.detach())*len(part);seen+=len(part)
   vy,vp,vl=eval_model(model,val);vm=metrics(vy,vp);rank=(vm['balanced_accuracy'],vm['roc_auc'] or 0,-vl)
   history.append({'epoch':epoch,'train_loss':total/seen,'validation_loss':vl,'validation_metrics':vm})
   if best_rank is None or rank>best_rank:best_rank=rank;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};stale=0
   else:stale+=1
   if stale>=PATIENCE:break
  model.load_state_dict(best_state);vy,vp,vl=eval_model(model,val)
  fold_records.append({'fold':fold,'train_subjects':len(train),'validation_subjects':len(val),'best_epoch':best_epoch,'validation_loss':vl,'validation_metrics':metrics(vy,vp)})
  histories.append(history)
  oof.extend([{'source':r['source'],'subject':r['subject'],'label':r['label'],'probability_parkinson':float(p),'fold':fold} for r,p in zip(val,vp)])
  print(name,f'fold={fold}',f'best_epoch={best_epoch}',f'val_balanced_accuracy={fold_records[-1]["validation_metrics"]["balanced_accuracy"]:.3f}',flush=True)
 oof=sorted(oof,key=lambda r:(r['source'],r['subject']));om=metrics([r['label'] for r in oof],[r['probability_parkinson'] for r in oof])
 result={'candidate':name,'hyperparameters':hp,'folds':fold_records,'mean_fold_balanced_accuracy':float(np.mean([r['validation_metrics']['balanced_accuracy'] for r in fold_records])),'mean_fold_roc_auc':float(np.mean([r['validation_metrics']['roc_auc'] for r in fold_records])),'out_of_fold_metrics':om,'median_best_epoch':int(np.median([r['best_epoch'] for r in fold_records])),'oof_predictions':oof,'history':histories}
 return result

def main():
 if OUT.exists() or MODEL_DIR.exists():raise FileExistsError('CV search output already exists; select a new version before rerunning.')
 OUT.mkdir(parents=True);MODEL_DIR.mkdir(parents=True);torch.set_num_threads(2)
 manifest,rows=read_rows();folds=make_folds(rows);results=[];start=time.perf_counter()
 for name,hp in CANDIDATES.items():results.append(train_candidate(name,hp,folds))
 results.sort(key=lambda r:(r['mean_fold_balanced_accuracy'],r['mean_fold_roc_auc']),reverse=True);selected=results[0]
 # CV is used for selection. Refit the selected candidate on the 78-subject pool,
 # using the median fold-best epoch, then make one final held-out test evaluation.
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 hp=selected['hyperparameters'];config={'model':{'name':'custom_cnn','input_channels':1,'num_classes':2,'dropout':hp['dropout'],'architecture':{'conv_channels':hp['channels'],'dense_units':hp['dense'],'pooling':'adaptive'}},'preprocessing':{'image_size':[128,128],'grayscale':True,'normalize':'minmax','input_normalization':'symmetric'},'inference':{'threshold':.5,'uncertainty_margin':.1}}
 model=build_model(config);optimizer=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay']);counts=torch.bincount(torch.tensor([r['label'] for r in rows]),minlength=2).float();criterion=torch.nn.CrossEntropyLoss(weight=len(rows)/(2*counts));rng=random.Random(SEED)
 for epoch in range(selected['median_best_epoch']):
  model.train();order=np.random.permutation(len(rows))
  for start in range(0,len(order),BATCH_SUBJECTS):
   part=[rows[i] for i in order[start:start+BATCH_SUBJECTS]];x,y=tensors(part);x=augment(x.flatten(0,1),rng,hp['degrees'],hp['translation']);logits=model(x).reshape(len(part),5,2).mean(1);target=torch.tensor([r['label'] for r in part],dtype=torch.long);loss=criterion(logits,target);optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);optimizer.step()
 selected_path=MODEL_DIR/'selected.pt';torch.save({'model_state_dict':model.state_dict(),'config':config,'model_name':'custom_cnn_cv','manifest_sha256':file_sha256(DATA/'split_manifest.json'),'selection':{'candidate':selected['candidate'],'median_best_epoch':selected['median_best_epoch'],'criterion':'three-fold subject-grouped out-of-fold balanced accuracy, then ROC-AUC'}},selected_path)
 test=[]
 for r in manifest['subjects']:
  if r['split']!='test':continue
  with np.load(r['path']) as z:image=z['images'].copy()
  test.append({**r,'images':torch.from_numpy(image).float().div_(255).unsqueeze(1)})
 y,p,loss=eval_model(model,test);tm=metrics(y,p);tm['cross_entropy']=loss;tm['subjects']=len(y)
 result={'dataset':'NYU+NTUA patient-level cohort','training_pool_subjects':len(rows),'test_subjects':len(test),'cv_folds':FOLDS,'split_manifest_sha256':file_sha256(DATA/'split_manifest.json'),'candidate_order_by_cv':[{'name':r['candidate'],'mean_fold_balanced_accuracy':r['mean_fold_balanced_accuracy'],'mean_fold_roc_auc':r['mean_fold_roc_auc'],'out_of_fold_metrics':r['out_of_fold_metrics'],'folds':r['folds']} for r in results],'selected_candidate':selected['candidate'],'selected_checkpoint':str(selected_path),'selected_checkpoint_sha256':file_sha256(selected_path),'test_metrics':tm,'test_predictions':[{'source':r['source'],'subject':r['subject'],'label':r['label'],'probability_parkinson':float(q)} for r,q in zip(test,p)],'elapsed_seconds':time.perf_counter()-start,'note':'Candidate selection used three-fold out-of-fold predictions from the 78-subject train+validation pool. Test results were evaluated once after selection. The 19-person test cohort was exposed in the preceding four-model experiment and should not be treated as a new untouched validation cohort.'}
 (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');(OUT/'cv_candidate_details.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in result.items() if k not in {'test_predictions'}},indent=2),flush=True)

if __name__=='__main__':main()
