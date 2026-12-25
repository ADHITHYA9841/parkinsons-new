"""Summarize the grouped Custom CNN search after its training run finishes."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/evaluation/custom_cnn_cv_v1'

def pct(x):return f'{100*x:.1f}%'

def main():
    data=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    ordered=data['candidate_order_by_cv'];names=[x['name'] for x in ordered]
    means=[x['mean_fold_balanced_accuracy'] for x in ordered]
    folds=[[f['validation_metrics']['balanced_accuracy'] for f in x['folds']] for x in ordered]
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(names));ax.bar(x,means,color=['#2f6f8f','#68a6a6','#9eb6c8']);
    for i,vals in enumerate(folds):ax.scatter([i]*len(vals),vals,color='#102c46',zorder=4)
    ax.set(xticks=x,xticklabels=[n.replace('_','\n') for n in names],ylabel='Balanced accuracy',ylim=(0,1),title='Custom CNN subject-grouped three-fold comparison');fig.tight_layout();fig.savefig(OUT/'cv_candidate_comparison.png',dpi=160);plt.close(fig)
    m=data['test_metrics'];best=ordered[0];cv=best['out_of_fold_metrics']
    lines=['# Custom CNN improvement search','',
      '## Protocol','',
      'Three Custom CNN configurations were compared with 3-fold, source-and-diagnosis-stratified subject-grouped cross-validation over the 78-subject train+validation pool. Five slices were aggregated into a subject-level logit. Candidate selection used mean fold balanced accuracy, then mean fold ROC-AUC. The 19-person test split was excluded from all candidate selection. The selected configuration was refit on the 78-subject pool for the median best fold epoch.', '',
      '| Candidate | Mean fold balanced accuracy | Mean fold ROC-AUC | OOF accuracy | OOF sensitivity | OOF specificity | OOF F1 | OOF ROC-AUC |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in ordered:
        o=c['out_of_fold_metrics'];lines.append(f"| {c['name']} | {pct(c['mean_fold_balanced_accuracy'])} | {c['mean_fold_roc_auc']:.3f} | {pct(o['accuracy'])} | {pct(o['sensitivity'])} | {pct(o['specificity'])} | {pct(o['f1'])} | {o['roc_auc']:.3f} |")
    lines += ['',f"Selected: **{data['selected_candidate']}**. Its out-of-fold accuracy was {pct(cv['accuracy'])}, balanced accuracy {pct(cv['balanced_accuracy'])}, and ROC-AUC {cv['roc_auc']:.3f}.",'',
      '## Held-out evaluation','',
      f"After selection, the chosen model was evaluated on the same 19-person test cohort used in the preceding four-model comparison: accuracy {pct(m['accuracy'])}, precision {pct(m['precision'])}, sensitivity {pct(m['sensitivity'])}, specificity {pct(m['specificity'])}, F1 {pct(m['f1'])}, and ROC-AUC {m['roc_auc']:.3f}. The 97% target was not reached.",'',
      'This 19-person test cohort had already been inspected in the earlier four-model experiment. The new model was selected only by out-of-fold predictions, but this is not an untouched external test. Treat the test numbers as exploratory and confirm on a fresh cohort.', '',
      '## Interpretation','',
      'The CV search is more conservative than a random image split because folds keep all slices from each patient together. Its out-of-fold result is the main candidate-selection evidence. With only 78 subjects in the search pool and 19 in each fold, results remain uncertain. Further training cannot make a 97% target valid without enough independent patients and a genuinely held-out cohort.', '',
      'The historical 95.97% and 91.94% image-level reports remain unverified because their checkpoint and held-out predictions are unavailable. Do not tune the threshold or choose a checkpoint to force a desired accuracy.', '',
      '## Artifacts','',
      '- `results.json`: selected model, test metrics, prediction list and protocol note.',
      '- `cv_candidate_details.json`: hyperparameters, fold metrics and out-of-fold predictions for every candidate.',
      '- `cv_candidate_comparison.png`: mean candidate scores and individual fold scores.',
      '- `models/custom_cnn_cv_v1/selected.pt`: selected refit checkpoint.', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f"Wrote {OUT/'REPORT.md'}")

if __name__=='__main__':main()
