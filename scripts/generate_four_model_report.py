"""Generate curves, quantitative XAI review, and the final comparison report."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.explainability.gradcam import make_gradcam_heatmap, heatmap_to_image, overlay_heatmap
from src.explainability.transformer_attention import transformer_attention_for_tensor
from src.models.cnn import build_model
from src.evaluation.metrics import precision_recall_curve_points, roc_curve_points

RUN_ID='v2'
OUT=ROOT/f'reports/evaluation/four_model_subject_comparison_{RUN_ID}'
MODELS=ROOT/f'models/four_model_subject_comparison_{RUN_ID}'
DATA=ROOT/'data/external/research_cohorts/processed'

def fmt(x): return 'N/A' if x is None else f'{x:.3f}'

def explainability():
    selection=json.loads((OUT/'selection_freeze.json').read_text(encoding='utf-8'))['models']
    manifest=json.loads((DATA/'split_manifest.json').read_text(encoding='utf-8'))
    tests=[]
    for row in manifest['subjects']:
        if row['split']!='test':continue
        with np.load(row['path']) as z:images=z['images'].copy()
        tests.append({**row,'images':torch.from_numpy(images).float().div(255).unsqueeze(1)})
    # One deterministic example from each available source/diagnosis cell.
    chosen=[]
    for source,label in [('nyu',0),('nyu',1),('ntua',0),('ntua',1)]:
        chosen.append(sorted((r for r in tests if r['source']==source and r['label']==label),key=lambda r:r['subject'])[0])
    names=list(selection)
    montage,axes=plt.subplots(len(names)+1,len(chosen),figsize=(12,3*(len(names)+1)))
    stats={}
    for model_i,name in enumerate(names):
        ckpt=torch.load(selection[name]['checkpoint'],map_location='cpu',weights_only=True)
        model=build_model(ckpt['config'],initialize_pretrained=False);model.load_state_dict(ckpt['model_state_dict']);model.eval()
        stats[name]=[]
        for col,row in enumerate(chosen):
            image_array=row['images'][2,0].numpy();original=Image.fromarray(np.uint8(np.clip(image_array,0,1)*255)).convert('RGB')
            x=row['images'][2:3]
            if name in {'resnet18','efficientnet_b0'}:
                x=x.expand(-1,3,-1,-1);x=(x-torch.tensor([.485,.456,.406]).view(1,3,1,1))/torch.tensor([.229,.224,.225]).view(1,3,1,1)
            else:x=(x-.5)/.5
            with torch.no_grad(): pred=int(model(x).argmax(1).item())
            cam=make_gradcam_heatmap(model,x,target_class=pred)
            cam_full=np.asarray(Image.fromarray(np.uint8(np.clip(cam,0,1)*255)).resize(original.size,Image.Resampling.BILINEAR),dtype=np.float32)/255
            mask=image_array>.08; energy=cam_full/(cam_full.sum()+1e-12)
            record={'subject':row['subject'],'source':row['source'],'true_label':row['label'],'predicted_label':pred,'foreground_energy_fraction':float(energy[mask].sum()),'center_x':float((energy*np.tile(np.linspace(0,1,energy.shape[1]),(energy.shape[0],1))).sum()),'center_y':float((energy*np.tile(np.linspace(0,1,energy.shape[0])[:,None],(1,energy.shape[1]))).sum())}
            stats[name].append(record)
            axes[model_i,col].imshow(overlay_heatmap(original,heatmap_to_image(cam,original.size),.42));axes[model_i,col].axis('off');axes[model_i,col].set_title(f"{row['source']} {'PD' if row['label'] else 'Control'}\n{row['subject']}",fontsize=8)
        axes[model_i,0].set_ylabel(name,fontsize=9)
    # Show Transformer attention in the final row; it is a different signal from Grad-CAM.
    hybrid_name='hybrid_cnn_transformer';entry=selection[hybrid_name];ckpt=torch.load(entry['checkpoint'],map_location='cpu',weights_only=True);hybrid=build_model(ckpt['config'],initialize_pretrained=False);hybrid.load_state_dict(ckpt['model_state_dict']);hybrid.eval()
    attention_stats=[]
    for col,row in enumerate(chosen):
        arr=row['images'][2,0].numpy();original=Image.fromarray(np.uint8(np.clip(arr,0,1)*255)).convert('RGB');x=(row['images'][2:3]-.5)/.5
        result=transformer_attention_for_tensor(hybrid,x,original,ckpt['config'])
        if result.get('available'):
            heat=result['heatmap'];axes[-1,col].imshow(result['overlay_image']);attention_stats.append({'subject':row['subject'],'source':row['source'],'true_label':row['label'],'center_x':float((heat*np.tile(np.linspace(0,1,heat.shape[1]),(heat.shape[0],1))).sum()/(heat.sum()+1e-12)),'center_y':float((heat*np.tile(np.linspace(0,1,heat.shape[0])[:,None],(1,heat.shape[1]))).sum()/(heat.sum()+1e-12))})
        else:axes[-1,col].imshow(original)
        axes[-1,col].axis('off')
    axes[-1,0].set_ylabel('Hybrid attention',fontsize=9)
    montage.tight_layout();montage.savefig(OUT/'explanation_comparison.png',dpi=160);plt.close(montage)
    xai={'examples':[{k:r[k] for k in ('source','subject','label')} for r in chosen],
         'gradcam_per_model':{name:{'mean_foreground_energy_fraction':float(np.mean([r['foreground_energy_fraction'] for r in vals])),'mean_center_x':float(np.mean([r['center_x'] for r in vals])),'mean_center_y':float(np.mean([r['center_y'] for r in vals])),'examples':vals} for name,vals in stats.items()},
         'hybrid_attention_examples':attention_stats,
         'interpretation':'Grad-CAM and attention maps are model attribution visualizations, not validated disease biomarkers. Foreground energy uses image intensity > 0.08 as a simple non-background mask and is only a descriptive image-space measure.'}
    (OUT/'explainability_summary.json').write_text(json.dumps(xai,indent=2),encoding='utf-8')
    return xai

def main(run_id=RUN_ID):
    global OUT, MODELS
    if not run_id.replace('_','').isalnum(): raise ValueError('run_id must contain only letters, numbers, and underscores')
    OUT=ROOT/f'reports/evaluation/four_model_subject_comparison_{run_id}'
    MODELS=ROOT/f'models/four_model_subject_comparison_{run_id}'
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    results=json.loads((OUT/'test_results.json').read_text(encoding='utf-8'))
    legacy=json.loads((ROOT/'reports/evaluation/phase5/summary.json').read_text(encoding='utf-8'))
    xai=explainability()
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,record in results.items():
        y=np.array([r['label'] for r in record['predictions']]);p=np.array([r['probability_parkinson'] for r in record['predictions']])
        fpr,tpr,_=roc_curve_points(y,p);precision,recall,_=precision_recall_curve_points(y,p)
        axes[0].plot(fpr,tpr,label=f"{name} AUC={record['metrics']['roc_auc']:.3f}")
        axes[1].plot(recall,precision,label=f"{name} AP={record['metrics']['average_precision']:.3f}")
    axes[0].plot([0,1],[0,1],'--',color='gray');axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out subject ROC')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='Held-out subject precision–recall');axes[0].legend(fontsize=7);axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'roc_pr_comparison.png',dpi=160);plt.close(fig)
    lines=['# Four-model MRI comparison with patient-level validation','',
      '## Protocol','',
      'All four candidates were trained and compared on the same NYU OpenNeuro plus NTUA subject cohort. The fixed, source-and-diagnosis-stratified split contains 59 training, 19 validation and 19 held-out test subjects. Each subject contributes five prepared axial T1 slices; training and evaluation average slice logits before the subject-level decision. No patient occurs in more than one split. Checkpoint selection used validation balanced accuracy, then validation ROC-AUC, then cross entropy. The threshold was fixed at 0.50. Test metrics were computed once after all checkpoints were frozen.','',
      '| Model | Validation balanced accuracy | Test accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,record in summary['models'].items():
        val=record['validation'];m=record['test'];lines.append(f"| {name} | {fmt(val.get('balanced_accuracy'))} | {fmt(m.get('accuracy'))} | {fmt(m.get('precision'))} | {fmt(m.get('sensitivity'))} | {fmt(m.get('specificity'))} | {fmt(m.get('f1'))} | {fmt(m.get('roc_auc'))} |")
    lines += ['', 'The held-out set has 19 people (6 controls and 13 Parkinson). Its majority-class accuracy is 13/19 = 68.4%; none of the four candidates exceeds that baseline. Accuracy and ROC-AUC bootstrap intervals are in `test_results.json`; with this sample size, intervals are expected to be wide.', '',
      '## Dataset and leakage checks','',
      'The 831-image Kaggle set has 610 Normal and 221 Parkinson images. The original audit found no byte-identical file duplicates, but no reliable patient identifiers; filename/series grouping is heuristic and labels align with distinct filename prefixes. Its near-duplicate audit found 42,806 perceptual-hash candidate pairs, including 327 pairs crossing the old train/validation/test split with thumbnail correlation ≥0.95 (none ≥0.99). The previous image-level scores of 95.97% for Custom CNN and 91.94% for CNN–Transformer have no corresponding checkpoint or prediction file and remain unverified. Existing frozen image-level evaluation on its split reported Custom CNN 51.6% and hybrid CNN–Transformer 68.0%, below the 77.9% majority baseline.', '',
      'For the patient-level benchmark, the prepared 97-subject cohort is used: 55 NYU and 42 NTUA subjects. The split manifest is hashed in `selection_freeze.json`; all five slices stay with their participant. The audit checked 485 sampled slices and found zero exact duplicate slice pairs and zero cross-subject pairs with 32×32 thumbnail correlation ≥0.99. This near-duplicate screen is heuristic and does not establish patient identity. Source-specific test metrics are included for NYU and NTUA because acquisition/site effects remain a concern.', '',
      '| Model | NYU accuracy | NYU ROC-AUC | NTUA accuracy | NTUA ROC-AUC |', '|---|---:|---:|---:|---:|']
    for name,record in results.items():
        by=record['metrics']['by_source'];lines.append(f"| {name} | {fmt(by['nyu']['accuracy'])} | {fmt(by['nyu']['roc_auc'])} | {fmt(by['ntua']['accuracy'])} | {fmt(by['ntua']['roc_auc'])} |")
    lines += ['', '### Original 831-image dataset: exploratory image-level comparison', '',
      'The existing frozen Phase 5 evaluation uses the original 831-image Kaggle dataset and one shared 122-image test split (95 Normal, 27 Parkinson). Patient independence is unverified, and the audit found 327 high-similarity candidate pairs crossing this split at thumbnail correlation ≥0.95. These results are shown for completeness but are not equivalent to the patient-level benchmark above.', '',
      '| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |', '|---|---:|---:|---:|---:|---:|---:|']
    for record in legacy:
        m=record['metrics'];lines.append(f"| {record['name']} | {fmt(m['accuracy'])} | {fmt(m['precision'])} | {fmt(m['sensitivity'])} | {fmt(m['specificity'])} | {fmt(m['f1'])} | {fmt(m['roc_auc'])} |")
    lines += ['',
      '## Training and model improvement','',
      'The Custom CNN uses adaptive pooling, dropout, mild affine augmentation, class-weighted patient-level loss and a validation-selected checkpoint. The CNN–Transformer keeps the project hybrid architecture and attention weights. ResNet18 and EfficientNet-B0 start from ImageNet V1 weights; each trains a classifier head and then fine-tunes the final feature block(s) with lower learning rates. All models receive five slices per training subject and are scored by subject. This evaluates a more appropriate unit than randomly split slices, but the cohort remains small.', '',
      '## Explainability','',
      'Grad-CAM overlays were generated for all four held-out models. Transformer attention overlays were generated for the hybrid. `explanation_comparison.png` shows four deterministic examples selected across source and diagnosis cells. In those four examples, mean Grad-CAM energy inside the simple foreground mask was ' + ', '.join(f"{name} {xai['gradcam_per_model'][name]['mean_foreground_energy_fraction']:.2f}" for name in xai['gradcam_per_model']) + '. EfficientNet-B0 had the lowest foreground fraction in this small visual sample; individual cases varied. Mean CAM centroids were near the image centre, as were hybrid attention centroids, which does not identify a disease-specific region. These measurements describe where the models responded; they do not show disease-specific biology. Review overlays for attention to background, sequence artifacts, and inconsistent anatomy, and interpret both saliency methods cautiously.', '',
      '## Figures and artifacts','',
      '- `metric_comparison.png`: accuracy, precision, sensitivity, specificity, F1 and ROC-AUC.',
      '- `confusion_matrices.png`: one matrix per model at threshold 0.50.',
      '- `roc_pr_comparison.png`: ROC and precision–recall curves.',
      '- `training_comparison.png`: train loss and validation balanced accuracy.',
      '- `explanation_comparison.png`: Grad-CAM for all models and hybrid attention.',
      '- `dataset_audit.json`, `split_counts.json`, `selection_freeze.json`, `test_results.json`, and per-model prediction CSVs preserve provenance and results.', '',
      '## Conclusion','',
      'The target of exceeding the unverified 95.97% historical accuracy is not assumed. Use the measured held-out patient results above. Nineteen test subjects are too few for a robust performance claim; a larger independently collected patient cohort and external validation are needed before any clinical interpretation. The application is for research demonstration only and is not a diagnostic tool.', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f"Wrote {OUT/'REPORT.md'} and explanation comparison.")

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',default=RUN_ID);args=parser.parse_args();main(args.run_id)
