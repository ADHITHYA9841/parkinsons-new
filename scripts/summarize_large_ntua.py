"""Add patient-count plots, confidence intervals, and a human-readable report."""
import json, csv, zipfile, re, collections
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/evaluation/large_ntua'
ARCHIVE=ROOT/'data/external/ntua-parkinson-dataset.zip'
r=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
m=r['metrics']; rows=r['subjects']
inventory=collections.Counter(); subjects=collections.defaultdict(set)
with zipfile.ZipFile(ARCHIVE) as z:
    for name in z.namelist():
        parts=name.replace('\\','/').split('/')
        if len(parts)<5 or parts[-2].lower()!='1.mri' or not parts[-1].lower().endswith('.png'): continue
        cohort=parts[1].strip().lower()
        if cohort.startswith('non pd'): label='control'
        elif cohort.startswith('pd'): label='parkinson'
        else: continue
        inventory[label+'_mri_pngs']+=1; subjects[label].add(parts[2])
inventory['subjects_with_png_mri']=sum(len(v) for v in subjects.values())
inventory['control_subjects_with_png_mri']=len(subjects['control'])
inventory['parkinson_subjects_with_png_mri']=len(subjects['parkinson'])
(OUT/'dataset_inventory.json').write_text(json.dumps({'source_archive':str(ARCHIVE),'archive_bytes':ARCHIVE.stat().st_size,**inventory},indent=2),encoding='utf-8')

def wilson(k,n,z=1.959963984540054):
    if n==0: return [None,None]
    p=k/n; den=1+z*z/n; center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(max(0,center-half)),float(min(1,center+half))]

cm=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]])
m['accuracy_wilson_95_ci']=wilson(m['tp']+m['tn'],m['subjects'])
m['sensitivity_wilson_95_ci']=wilson(m['tp'],m['tp']+m['fn'])
m['specificity_wilson_95_ci']=wilson(m['tn'],m['tn']+m['fp'])
(OUT/'results.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
with (OUT/'test_subject_predictions.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['subject','true_label','probability_parkinson','predicted_label','correct'])
    w.writeheader()
    for x in rows: w.writerow({'subject':x['subject'],'true_label':x['label'],'probability_parkinson':f"{x['probability_parkinson']:.8f}",'predicted_label':int(x['probability_parkinson']>=.5),'correct':int((x['probability_parkinson']>=.5)==x['label'])})

fig,ax=plt.subplots(figsize=(7,4)); names=['Train','Validation','Test']; control=[r['split_counts'][s]['controls'] for s in ('train','validation','test')]; pd=[r['split_counts'][s]['parkinson'] for s in ('train','validation','test')]; x=np.arange(3); ax.bar(x,control,label='Control'); ax.bar(x,pd,bottom=control,label='Parkinson');
for i,(a,b) in enumerate(zip(control,pd)): ax.text(i,a+b+.3,f'{a+b} subjects',ha='center')
ax.set_xticks(x,names); ax.set_ylabel('Number of subjects'); ax.set_title('Patient-level split composition'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'split_composition.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4)); ordered=sorted(rows,key=lambda x:(x['label'],x['probability_parkinson'])); xx=np.arange(len(ordered)); colors=['#3c78d8' if x['label']==0 else '#d9534f' for x in ordered]; ax.bar(xx,[x['probability_parkinson'] for x in ordered],color=colors); ax.axhline(.5,color='black',linestyle='--',linewidth=1,label='Decision threshold 0.5'); ax.set(xticks=xx,xticklabels=[x['subject'] for x in ordered],ylabel='Predicted Parkinson probability',ylim=(0,1),title='Held-out subject probabilities'); ax.tick_params(axis='x',rotation=60); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'test_subject_probabilities.png',dpi=160); plt.close(fig)

fmt=lambda v:f'{100*v:.1f}%'
report=f'''# Large NTUA CustomCNN experiment

## Result

The experiment used the NTUA Parkinson MRI dataset, available from the [dataset repository](https://github.com/ails-lab/ntua-parkinson-dataset). The repository describes 78 participants. The downloaded archive contains MRI PNGs for 71 participants (21 control, 50 Parkinson); the machine-readable [archive inventory](dataset_inventory.json) records file counts. The prepared experiment uses one selected axial T1 series and five central slices for each of 42 participants for whom that selection was available. The included subject split was **26 train (8 controls, 18 Parkinson), 8 validation (2 controls, 6 Parkinson), 8 test (2 controls, 6 Parkinson)**. All slices belonging to a participant stayed in that participant's split.

The best checkpoint was selected on validation balanced accuracy at epoch {r['best_epoch']}. It was evaluated once on the held-out test patients at a fixed probability threshold of 0.50. Results: **accuracy {fmt(m['accuracy'])}, precision {fmt(m['precision'])}, sensitivity {fmt(m['recall_sensitivity'])}, specificity {fmt(m['specificity'])}, F1 {fmt(m['f1'])}, balanced accuracy {fmt(m['balanced_accuracy'])}, ROC AUC {m['roc_auc']:.3f}, average precision {m['average_precision']:.3f}, MCC {m['mcc']:.3f}, Cohen's kappa {m['cohen_kappa']:.3f}**. The requested >95% level was not reached.

Confusion counts (control is negative, Parkinson positive): TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}. The test set contains only two controls, so specificity is either 0%, 50%, or 100%. Wilson 95% intervals are accuracy {fmt(m['accuracy_wilson_95_ci'][0])}–{fmt(m['accuracy_wilson_95_ci'][1])}, sensitivity {fmt(m['sensitivity_wilson_95_ci'][0])}–{fmt(m['sensitivity_wilson_95_ci'][1])}, and specificity {fmt(m['specificity_wilson_95_ci'][0])}–{fmt(m['specificity_wilson_95_ci'][1])}. These broad intervals show that this is a small feasibility experiment, not a precise clinical performance estimate.

## Calculations

With TP={m['tp']}, TN={m['tn']}, FP={m['fp']}, FN={m['fn']} and N={m['subjects']}:

- Accuracy = (TP + TN) / N = ({m['tp']} + {m['tn']}) / {m['subjects']} = {m['accuracy']:.4f}.
- Precision (positive predictive value) = TP / (TP + FP) = {m['tp']} / ({m['tp']} + {m['fp']}) = {m['precision']:.4f}.
- Sensitivity (recall) = TP / (TP + FN) = {m['tp']} / ({m['tp']} + {m['fn']}) = {m['recall_sensitivity']:.4f}.
- Specificity = TN / (TN + FP) = {m['tn']} / ({m['tn']} + {m['fp']}) = {m['specificity']:.4f}.
- F1 = 2 × precision × recall / (precision + recall) = {m['f1']:.4f}.
- Balanced accuracy = (sensitivity + specificity) / 2 = {m['balanced_accuracy']:.4f}.
- ROC AUC = trapezoidal area under the ROC curve from patient probabilities = {m['roc_auc']:.4f}.
- Average precision = area under the patient precision–recall step curve = {m['average_precision']:.4f}.
- MCC = (TP×TN − FP×FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)) = {m['mcc']:.4f}.
- Cohen's kappa = (observed agreement − expected agreement) / (1 − expected agreement) = {m['cohen_kappa']:.4f}.
- Patient probability = softmax of the arithmetic mean of the five slices' two-class logits, taking the Parkinson class; patient prediction is 1 when that probability ≥ 0.50.
- Weighted cross entropy used class weights n / (2 × class_count) and was averaged per patient. Optimizer: AdamW, learning rate 0.00035, weight decay 0.001. Model: 76,306 trainable parameters, three convolutional blocks (16, 32, 64 channels), dropout 0.45, 128×128 grayscale slices.

## Figures and files

- [Training loss and validation curves](training_curves.png)
- [Held-out confusion matrix](confusion_matrix.png)
- [ROC and precision–recall curves](roc_pr_curves.png)
- [Train/validation/test subject composition](split_composition.png)
- [Held-out subject probabilities](test_subject_probabilities.png)
- [Machine-readable metrics, split, training history, and predictions](results.json)
- [Held-out patient predictions](test_subject_predictions.csv)
- [Source archive inventory](dataset_inventory.json)
- Model weights: `models/large_ntua/custom_cnn.pt`

## Limits

This open source is large by image count, but the effective sample is measured in people, not slices. The available selected T1 subset has 42 people and only two controls in the test set. The 2.45 GB archive was inventoried in place; expanding it with the Windows extractor failed on filenames containing colons, so training used the repository's existing prepared 42-person T1 subset rather than all archive participants. The full archive has many sequences, and their mix varies between groups; simply adding every slice could introduce acquisition/sequence shortcuts and would not produce a fair patient-level validation. Repeated slice sampling does not increase the independent patient count. The reported test result is therefore not evidence of >95% generalization, and the model is not a diagnostic tool.

The PPMI cohort is substantially larger but requires an approved account and data-use agreement via the [official access process](https://www.ppmi-info.org/access-data-specimens/download-data/); it cannot be treated as openly downloadable here. Another public MRI collection, [OpenNeuro ds005892](https://openneuro.org/datasets/ds005892/versions/1.0.0), has 55 participants and is resting-state fMRI, so it does not directly expand this structural T1 task. The [Mendeley NeuroMRI image set](https://data.mendeley.com/datasets/pkmft4d27w/1) has many 2D images but lacks subject identifiers and its classes come from separate source collections, making it unsuitable for a leakage-resistant patient-level test.
'''
(OUT/'REPORT.md').write_text(report,encoding='utf-8')
print('Wrote report, confidence intervals, patient predictions, and additional figures.')
