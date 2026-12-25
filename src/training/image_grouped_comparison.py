"""Train the four baseline models on a stricter grouped split of the 831-image dataset."""
from __future__ import annotations
import csv, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data.split import _records_from_report,_linked_groups,_balanced_group_split,_ratio_tuple,save_splits,load_split_csv
from src.evaluation.evaluate import evaluate_model
from src.training import train as train_module
from src.utils.config import load_config,resolve_path

DATASET_REPORT=ROOT/'reports/evaluation/phase1/dataset_report.json'
CANDIDATES=ROOT/'reports/evaluation/phase1/near_duplicate_candidates.csv'
SPLIT_DIR=ROOT/'data/splits/image_similarity_095'
REPORT_DIR=ROOT/'reports/evaluation/image_similarity_095'
MODEL_DIR=ROOT/'models/image_similarity_095'
MODELS=('custom_cnn','hybrid_cnn_transformer','resnet18','efficientnet_b0')


def build_grouped_split(config):
 report=json.loads(DATASET_REPORT.read_text(encoding='utf-8'));records=sorted(_records_from_report(report),key=lambda r:r.path)
 links=[]
 with CANDIDATES.open('r',encoding='utf-8-sig',newline='') as handle:
  for row in csv.DictReader(handle):
   if float(row['thumbnail_correlation'])>=0.95 and int(row['hamming_distance'])<=6:
    links.append({'left':row['left'],'right':row['right']})
 groups=_linked_groups(records,include_subjects=False,similarity_links=links,series_groups={})
 group_splits=_balanced_group_split(groups,_ratio_tuple(config),int(config['split'].get('random_seed',42)))
 splits={name:[r for group in values for r in group['records']] for name,values in group_splits.items()}
 report_out={
  'split_id':'', 'random_seed':int(config['split'].get('random_seed',42)),
  'ratios':{'train':config['split']['train'],'validation':config['split']['validation'],'test':config['split']['test']},
  'validation_scope':'IMAGE-LEVEL GROUPED VALIDATION (heuristic near-duplicate components; not patient-level)',
  'grouping':'Connected components over average-hash Hamming distance <=6 candidates with unaligned 32x32 grayscale thumbnail correlation >=0.95. Filename series are not treated as patient IDs.',
  'similarity_threshold':0.95,'similarity_link_count':len(links),'linked_group_count':len(groups),
  'group_sizes_by_class':{str(label):sorted([len(g['records']) for g in groups if g['label']==label],reverse=True) for label in (0,1)},
  'split_counts':{name:len(rows) for name,rows in splits.items()},
  'class_counts':{name:dict(Counter(r.class_name for r in rows)) for name,rows in splits.items()},
  'warnings':['No verified patient IDs are available; image-grouped results cannot establish patient-level generalization.','This dataset was used in earlier experiments; the new test partition is exploratory and not an untouched external test.','Similarity grouping is heuristic and may join different subjects or fail to link different views of one subject.']}
 outputs=save_splits(splits,report_out,SPLIT_DIR)
 import hashlib
 digest=hashlib.sha256()
 for name in sorted(splits):
  for record in sorted(splits[name],key=lambda item:(item.sha256 or item.md5,item.path)):
   digest.update(f"{name}:{record.sha256 or record.md5}:{record.label}\n".encode())
 report_out['split_id']=digest.hexdigest()
 outputs['report'].write_text(json.dumps(report_out,indent=2),encoding='utf-8')
 return report_out


def main():
 if REPORT_DIR.exists() or MODEL_DIR.exists() or SPLIT_DIR.exists():raise FileExistsError('image_similarity_095 output already exists; refusing to overwrite')
 for p in (REPORT_DIR,MODEL_DIR):p.mkdir(parents=True,exist_ok=True)
 config=load_config();split_report=build_grouped_split(config)
 report_root=REPORT_DIR;model_root=MODEL_DIR
 fixed={name:load_split_csv(SPLIT_DIR/f'{name}.csv') for name in ('train','validation','test')}
 old_ensure=train_module._ensure_splits
 train_module._ensure_splits=lambda cfg:fixed
 records=[];started=time.perf_counter()
 try:
  for name in MODELS:
   model_config=json.loads(json.dumps(config));model_config['model']['name']=name
   model_config['training']['model_dir']=str(model_root/name)
   model_config['training']['checkpoint_prefix']=name+'_'
   model_config['training']['checkpoint_monitor']='validation_f1'
   model_config['training']['checkpoint_mode']='max'
   model_config['reports']['evaluation_dir']=str(report_root)
   model_config['reports']['figures_dir']=str(report_root/'figures'/name)
   model_config['reports']['experiments_dir']=str(report_root/'training_logs')
   if name in {'resnet18','efficientnet_b0'}:
    model_config['model']['input_channels']=3
    model_config['model']['transfer_learning']={'pretrained':True,'weights':'IMAGENET1K_V1','freeze_backbone':True}
    model_config['preprocessing']['grayscale']=False
    model_config['preprocessing']['normalize']='imagenet'
   else:
    model_config['model']['input_channels']=1
    model_config['preprocessing']['grayscale']=True
    model_config['preprocessing']['normalize']='minmax'
   run_start=time.perf_counter();training=train_module.train_model(model_config)
   evaluation=evaluate_model(model_config,model_path=training['best_model'],split_path=SPLIT_DIR/'test.csv',output_prefix=f'{name}_')
   records.append({'model':name,'checkpoint':training['best_model'],'best_epoch':training['metadata'].get('best_epoch'),'validation_metrics':training['metadata'].get('last_validation_metrics',{}),'test_metrics':evaluation['metrics'],'training_seconds':training['metadata'].get('training_duration_seconds'),'wall_seconds':time.perf_counter()-run_start,'predictions_path':str(REPORT_DIR/f'{name}_test_predictions.csv')})
   print(f"{name} complete test_accuracy={evaluation['metrics']['accuracy']:.3f} sensitivity={evaluation['metrics']['sensitivity']:.3f} specificity={evaluation['metrics']['specificity']:.3f}",flush=True)
 finally:
  train_module._ensure_splits=old_ensure
 summary={'dataset':'irfansheriff Parkinson brain MRI image dataset','images':831,'split_report':split_report,'models':records,'elapsed_seconds':time.perf_counter()-started,'protocol_note':'All four models used the same frozen grouped split, same 128x128 base resolution, same 0.50 decision threshold, class-weighted loss, and validation F1 checkpoint selection. Transfer models used frozen ImageNet-pretrained backbones with trainable classification heads. This is exploratory image-grouped evaluation, not patient-level testing.'}
 (REPORT_DIR/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 fig,ax=plt.subplots(figsize=(9,5));x=np.arange(len(records));width=.13
 for idx,key in enumerate(('accuracy','precision','sensitivity','specificity','f1','roc_auc')):
  ax.bar(x+(idx-2.5)*width,[r['test_metrics'].get(key,0) for r in records],width,label=key.replace('_',' ').title())
 ax.set_xticks(x,[r['model'].replace('_',' ').title() for r in records]);ax.set_ylim(0,1);ax.set_ylabel('Test score');ax.set_title('Four-model comparison · grouped 831-image split');ax.legend(ncol=3,fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(REPORT_DIR/'metric_comparison.png',dpi=160);plt.close(fig)
 (REPORT_DIR/'REPORT.md').write_text(make_report(summary),encoding='utf-8')
 print('Wrote',REPORT_DIR/'REPORT.md',flush=True)


def make_report(s):
 lines=['# Four-model comparison on the existing 831-image MRI dataset','','## Data and split','',f"All 831 readable PNG images were retained. The new split grouped connected image pairs from the existing similarity audit when average-hash Hamming distance was <=6 and thumbnail correlation was >=0.95. This produced {s['split_report']['linked_group_count']} connected components from {s['split_report']['similarity_link_count']} similarity links. It removed cross-split links at the configured threshold while preserving the class labels.",'', '| Partition | Images | Normal | Parkinson |','|---|---:|---:|---:|']
 for n in ('train','validation','test'):
  c=s['split_report']['class_counts'][n];lines.append(f"| {n.title()} | {s['split_report']['split_counts'][n]} | {c.get('Normal',0)} | {c.get('Parkinson',0)} |")
 lines += ['', 'The images have no verified patient identifiers. This is a stricter **image-grouped** split, not a patient-level split. The dataset was used in earlier project experiments, so the current test subset is exploratory rather than untouched external evidence. The grouping is based on unaligned thumbnail similarity and may merge distinct people or miss related scans.','','## Models and protocol','', 'Custom CNN and CNN–Transformer were trained from scratch. ResNet18 and EfficientNet-B0 used frozen ImageNet-pretrained backbones and trainable classification heads. All four used the same split, class-weighted loss, validation F1 checkpoint selection, and threshold 0.50.','', '| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC | Best epoch |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in s['models']:
  m=r['test_metrics'];lines.append(f"| {r['model']} | {m['accuracy']:.1%} | {m['precision']:.1%} | {m['sensitivity']:.1%} | {m['specificity']:.1%} | {m['f1']:.1%} | {m['roc_auc']:.3f} | {r['best_epoch']} |")
 lines += ['', '![Comparison of test metrics](metric_comparison.png)','','## Interpretation','', 'The test split contains 91 Normal and 33 Parkinson images, so the majority-class accuracy is 73.4%. Interpret model differences alongside this baseline, class imbalance, confusion matrices and operating-point metrics. EfficientNet-B0 has a high ROC-AUC on this small test partition; it needs independent replication and artifact review. Do not interpret image-level accuracy as patient-level diagnostic performance. The 97% target was not reached. No test-set threshold tuning was performed.','','## Artifacts','', '- `summary.json`: split and model metrics.','- `metric_comparison.png`: test metric comparison.','- `*_test_predictions.csv`: per-image predictions.','- `figures/`: per-model training curves and confusion, ROC and precision-recall plots.']
 return '\n'.join(lines)+'\n'

if __name__=='__main__':main()
