"""Patient-grouped CustomCNN experiment on the NTUA MRI cohort."""
from __future__ import annotations
import json, random, time
from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef, cohen_kappa_score, roc_curve, precision_recall_curve)
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.cnn import build_model, count_parameters
BASE=ROOT/'data/external/research_cohorts/processed'
OUT=ROOT/'reports/evaluation/large_ntua'
MODEL=ROOT/'models/large_ntua'
SEED=42
torch.set_num_threads(2)

def load():
    manifest=json.loads((BASE/'split_manifest.json').read_text(encoding='utf-8'))
    rows=[r for r in manifest['subjects'] if r['source']=='ntua']
    arrays=[]
    for r in rows:
        with np.load(r['path']) as f: a=f['images']
        # Stored MRI slices are uint8 128x128; single grayscale channel.
        arrays.append(torch.from_numpy(a.copy()).float().div_(255).unsqueeze(1))
    return rows, arrays

def score(model, arrays, rows, device):
    model.eval(); preds=[]; labels=[]; losses=[]
    with torch.no_grad():
        for x,r in zip(arrays,rows):
            x=x.to(device); y=torch.tensor([r['label']],device=device)
            logits=model(x).mean(0,keepdim=True)
            losses.append(torch.nn.functional.cross_entropy(logits,y).item())
            preds.append(torch.softmax(logits,1)[0,1].item()); labels.append(r['label'])
    return np.array(labels),np.array(preds),float(np.mean(losses))

def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    OUT.mkdir(parents=True,exist_ok=False); MODEL.mkdir(parents=True,exist_ok=False)
    rows,arrays=load(); parts={s:[(r,a) for r,a in zip(rows,arrays) if r['split']==s] for s in ('train','validation','test')}
    summary={s:{'subjects':len(v),'controls':sum(r['label']==0 for r,_ in v),'parkinson':sum(r['label']==1 for r,_ in v)} for s,v in parts.items()}
    cfg={'model':{'name':'custom_cnn','input_channels':1,'num_classes':2,'dropout':0.45,'architecture':{'conv_channels':[16,32,64],'dense_units':64}},'preprocessing':{'image_size':[128,128]}}
    model=build_model(cfg); device=torch.device('cpu'); model.to(device)
    train=parts['train']; val=parts['validation']; test=parts['test']
    # Patient batches: each patient contributes one label and the mean slice-level logits.
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.00035,weight_decay=0.001)
    counts=torch.tensor([sum(r['label']==i for r,_ in train) for i in (0,1)],dtype=torch.float32)
    criterion=torch.nn.CrossEntropyLoss(weight=counts.sum()/(2*counts))
    history=[]; best=-1; best_epoch=0; start=time.time()
    for epoch in range(1,26):
        model.train(); order=np.random.permutation(len(train)); batch_loss=[]
        for start_i in range(0,len(order),4):
            batch=[train[i] for i in order[start_i:start_i+4]]
            x=torch.cat([a for _,a in batch]).to(device); sizes=[len(a) for _,a in batch]
            logits=model(x); chunks=logits.split(sizes); subject_logits=torch.stack([c.mean(0) for c in chunks])
            y=torch.tensor([r['label'] for r,_ in batch],dtype=torch.long,device=device)
            loss=criterion(subject_logits,y); optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2); optimizer.step()
            batch_loss.append(loss.item())
        vy,vp,vl=score(model,[a for _,a in val],[r for r,_ in val],device)
        pred=(vp>=0.5).astype(int); acc=accuracy_score(vy,pred); bal=balanced_accuracy_score(vy,pred)
        history.append({'epoch':epoch,'train_loss':float(np.mean(batch_loss)),'val_loss':vl,'val_accuracy':float(acc),'val_balanced_accuracy':float(bal),'val_roc_auc':float(roc_auc_score(vy,vp))})
        # Predeclared validation selection metric (balanced accuracy, then ROC AUC).
        rank=(bal,roc_auc_score(vy,vp),-vl)
        if rank>(best,history[best_epoch-1]['val_roc_auc'] if best_epoch else -1,float('-inf')):
            best=bal; best_epoch=epoch; torch.save(model.state_dict(),MODEL/'custom_cnn.pt')
        if epoch>=best_epoch+7: break
    model.load_state_dict(torch.load(MODEL/'custom_cnn.pt',map_location=device,weights_only=True))
    y,p,loss=score(model,[a for _,a in test],[r for r,_ in test],device); pred=(p>=.5).astype(int)
    cm=confusion_matrix(y,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    metrics={'subjects':len(y),'threshold':0.5,'confusion_matrix_labels':['control','parkinson'],'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
      'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),
      'recall_sensitivity':float(recall_score(y,pred,zero_division=0)),'specificity':float(tn/max(1,tn+fp)),
      'f1':float(f1_score(y,pred,zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
      'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p)),
      'mcc':float(matthews_corrcoef(y,pred)),'cohen_kappa':float(cohen_kappa_score(y,pred)),'cross_entropy':loss}
    result={'dataset':'NTUA Parkinson MRI','unit':'subject','seed':SEED,'split_counts':summary,'best_epoch':best_epoch,'training_seconds':time.time()-start,'trainable_parameters':count_parameters(model),'metrics':metrics,'history':history,'subjects':[{ 'subject':r['subject'],'label':r['label'],'probability_parkinson':float(q),'split':'test'} for (r,_),q in zip(test,p)]}
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    # Training traces
    fig,ax=plt.subplots(1,2,figsize=(11,4)); ax[0].plot([h['epoch'] for h in history],[h['train_loss'] for h in history],label='train'); ax[0].plot([h['epoch'] for h in history],[h['val_loss'] for h in history],label='validation'); ax[0].set(xlabel='Epoch',ylabel='Cross entropy',title='Loss'); ax[0].legend(); ax[1].plot([h['epoch'] for h in history],[h['val_accuracy'] for h in history],label='accuracy'); ax[1].plot([h['epoch'] for h in history],[h['val_balanced_accuracy'] for h in history],label='balanced accuracy'); ax[1].set(xlabel='Epoch',ylabel='Score',ylim=(0,1),title='Validation performance'); ax[1].legend(); fig.tight_layout(); fig.savefig(OUT/'training_curves.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Control','Parkinson'],yticklabels=['Control','Parkinson'],xlabel='Predicted',ylabel='Actual',title='Held-out subject confusion matrix');
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout(); fig.savefig(OUT/'confusion_matrix.png',dpi=160); plt.close(fig)
    fpr,tpr,_=roc_curve(y,p); prec,rec,_=precision_recall_curve(y,p); fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].plot(fpr,tpr,label=f"AUC {metrics['roc_auc']:.3f}"); ax[0].plot([0,1],[0,1],'--',color='gray'); ax[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Subject ROC'); ax[0].legend(); ax[1].plot(rec,prec,label=f"AP {metrics['average_precision']:.3f}"); ax[1].set(xlabel='Recall',ylabel='Precision',title='Subject precision–recall'); ax[1].legend(); fig.tight_layout(); fig.savefig(OUT/'roc_pr_curves.png',dpi=160); plt.close(fig)
    print(json.dumps({'split_counts':summary,'best_epoch':best_epoch,'metrics':metrics,'output':str(OUT)},indent=2),flush=True)
if __name__=='__main__': main()
