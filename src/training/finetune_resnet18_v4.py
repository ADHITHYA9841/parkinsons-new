"""Fine-tune transfer-model final blocks on the grouped 831-image training split."""
from __future__ import annotations
import copy,csv,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.models.cnn import build_model
from src.data.split import load_split_csv
from src.training import train as train_module
from src.utils.config import load_config

SPLIT=ROOT/'data/splits/image_similarity_095';OUT=ROOT/'models/image_similarity_095_finetune_v4';REPORT=ROOT/'reports/evaluation/image_similarity_095/finetune_results_v4.json'
MAX_EPOCHS=10;PATIENCE=3;SEED=417

def metrics(y,p):
 pred=(p>=.5).astype(int);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return {'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'sensitivity':float(recall_score(y,pred,zero_division=0)),'specificity':float(tn/(tn+fp)),'f1':float(f1_score(y,pred,zero_division=0)),'roc_auc':float(roc_auc_score(y,p)),'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]]}

def forward_partial(model,name,x):
 if name=='resnet18':
  with torch.no_grad():
   x=model.maxpool(model.relu(model.bn1(model.conv1(x))))
   x=model.layer1(x);x=model.layer2(x);x=model.layer3(x)
  x=model.layer4(x);return model.fc(model.avgpool(x).flatten(1))
 blocks=list(model.features.children())
 with torch.no_grad():
  for block in blocks[:-2]:x=block(x)
 for block in blocks[-2:]:x=block(x)
 return model.classifier(model.avgpool(x).flatten(1))

def evaluate(model,name,loader,device):
 model.eval();ys=[];ps=[];losses=[]
 with torch.no_grad():
  for x,y in loader:
   x=x.to(device);y=y.to(device);logits=forward_partial(model,name,x);losses.append(float(F.cross_entropy(logits,y)));ys.extend(y.cpu().numpy().tolist());ps.extend(logits.softmax(1)[:,1].cpu().numpy().tolist())
 yy=np.asarray(ys);pp=np.asarray(ps);return metrics(yy,pp),float(np.mean(losses)),yy,pp

def train_one(name,config,splits,device):
 checkpoint=ROOT/f'models/image_similarity_095_finetune_v3/{name}/best_finetuned.pt';raw=torch.load(checkpoint,map_location='cpu',weights_only=False);model_config=copy.deepcopy(raw['config']);model_config['model']['transfer_learning']['freeze_backbone']=False
 model=build_model(model_config,initialize_pretrained=False).to(device);model.load_state_dict(raw['model_state_dict'])
 for p in model.parameters():p.requires_grad=False
 if name=='resnet18':
  blocks=[model.layer2,model.layer3,model.layer4];head=model.fc
 else:blocks=list(model.features.children())[-2:];head=model.classifier
 for block in blocks:
  for p in block.parameters():p.requires_grad=True
 for p in head.parameters():p.requires_grad=True
 train_count=np.bincount(np.array([int(r['label']) for r in splits['train']]),minlength=2);weights=torch.tensor([len(splits['train'])/(2*max(1,n)) for n in train_count],dtype=torch.float32,device=device)
 criterion=torch.nn.CrossEntropyLoss(weight=weights,label_smoothing=.02)
 if name=='resnet18':backbone_params=[p for b in blocks for p in b.parameters() if p.requires_grad]
 else:backbone_params=[p for b in blocks for p in b.parameters() if p.requires_grad]
 optimizer=torch.optim.AdamW([{'params':backbone_params,'lr':2e-6},{'params':[p for p in head.parameters() if p.requires_grad],'lr':1e-5}],weight_decay=.0005)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=MAX_EPOCHS,eta_min=2e-6)
 model.eval();[b.train() for b in blocks];head.train()
 data_config=copy.deepcopy(config);data_config['model']=copy.deepcopy(model_config['model']);data_config['preprocessing']=copy.deepcopy(model_config['preprocessing'])
 train_loader,val_loader,_=train_module._make_dataloaders(data_config,splits).values()
 baseline,base_loss,_,_=evaluate(model,name,val_loader,device);best_rank=(baseline['accuracy'],baseline['sensitivity']+baseline['specificity'],-base_loss);best_epoch=0;best_state=copy.deepcopy(model.state_dict());stale=0;history=[];start=time.perf_counter()
 print(name,'initial_validation',baseline,'loss',base_loss,flush=True)
 for epoch in range(1,MAX_EPOCHS+1):
  model.eval();[b.train() for b in blocks];head.train();loss_sum=0.;correct=0;count=0
  for x,y in train_loader:
   x=x.to(device);y=y.to(device);logits=forward_partial(model,name,x);loss=criterion(logits,y);optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0);optimizer.step();loss_sum+=float(loss.detach())*len(y);correct+=int((logits.argmax(1)==y).sum());count+=len(y)
  scheduler.step();vm,vl,_,_=evaluate(model,name,val_loader,device);rank=(vm['accuracy'],vm['sensitivity']+vm['specificity'],-vl);entry={'epoch':epoch,'train_loss':loss_sum/count,'train_accuracy':correct/count,'validation_loss':vl,'validation_metrics':vm};history.append(entry)
  print(name,f"epoch={epoch}",f"train_acc={correct/count:.3f}",f"val_acc={vm['accuracy']:.3f}",f"val_balanced={(vm['sensitivity']+vm['specificity'])/2:.3f}",flush=True)
  if rank>best_rank:
   best_rank=rank;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());stale=0
  else:stale+=1
  if stale>=PATIENCE:break
 model.load_state_dict(best_state);best,best_loss,_,_=evaluate(model,name,val_loader,device)
 folder=OUT/name;folder.mkdir(parents=True,exist_ok=True);dest=folder/'best_finetuned.pt';torch.save({'model_state_dict':best_state,'config':model_config,'model_name':name+'_fine_tuned','selection':{'best_epoch':best_epoch,'criterion':'validation accuracy, then sensitivity+specificity, then validation cross entropy'},'base_checkpoint':str(checkpoint)},dest)
 return {'model':name,'base_checkpoint':str(checkpoint),'checkpoint':str(dest),'initial_validation_metrics':baseline,'initial_validation_loss':base_loss,'best_epoch':best_epoch,'best_validation_metrics':best,'best_validation_loss':best_loss,'history':history,'training_seconds':time.perf_counter()-start}

def main():
 if OUT.exists() or REPORT.exists():raise FileExistsError('Fine-tuning output already exists; refusing to overwrite.')
 OUT.mkdir(parents=True);torch.set_num_threads(2);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 config=load_config();config['training']['batch_size']=16;config['training']['num_workers']=0
 splits={name:load_split_csv(SPLIT/f'{name}.csv') for name in ('train','validation','test')};device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');all_start=time.perf_counter();records=[]
 for name in ('resnet18',):records.append(train_one(name,config,splits,device))
 result={'dataset':'original 831-image MRI; image similarity grouped split','split_id':json.loads((SPLIT/'split_report.json').read_text(encoding='utf-8'))['split_id'],'training_images':len(splits['train']),'validation_images':len(splits['validation']),'test_images':len(splits['test']),'test_evaluated':False,'fine_tuning':'third-stage ResNet18 fine-tuning from v3 checkpoint; unfreeze layer2, layer3, layer4; smaller differential learning rates; label smoothing 0.02; validation accuracy checkpoint selection at threshold 0.50','models':records,'elapsed_seconds':time.perf_counter()-all_start,'note':'Candidate selection is based on the same 125-image validation split and can overfit. No test metrics are reported. No verified patient IDs are available.'}
 REPORT.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({'models':[{'model':r['model'],'baseline':r['initial_validation_metrics'],'fine_tuned':r['best_validation_metrics'],'best_epoch':r['best_epoch']} for r in records],'elapsed_seconds':result['elapsed_seconds']},indent=2),flush=True)
if __name__=='__main__':main()
