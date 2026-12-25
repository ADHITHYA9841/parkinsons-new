from __future__ import annotations
import json, random
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'data/external/research_cohorts/processed/split_manifest.json'
TAOWU=ROOT/'data/external/taowu_pd_mri/processed/taowu_manifest.json'
OUT=ROOT/'data/external/taowu_external_evaluation'

def main():
 if OUT.exists():raise FileExistsError(f'Refusing to overwrite {OUT}')
 old=json.loads(OLD.read_text(encoding='utf-8'));taowu=json.loads(TAOWU.read_text(encoding='utf-8'))
 rows=[]
 for row in old['subjects']:
  rows.append({**row,'split':'validation' if row['split']=='validation' else 'train'})
 rng=random.Random(2026)
 for label in (0,1):
  group=[row for row in taowu['subjects'] if row['label']==label]
  rng.shuffle(group)
  if len(group)!=20:raise ValueError(f'Expected 20 Taowu subjects for label {label}, found {len(group)}')
  for i,row in enumerate(group):
   split='train' if i<5 else 'validation' if i<10 else 'test'
   rows.append({**row,'split':split})
 OUT.mkdir(parents=True)
 manifest={'seed':2026,'purpose':'Train on original NYU+NTUA plus a subset of Taowu; hold out 20 Taowu participants (10 per class) as a new test cohort. Existing NYU+NTUA prior test participants are included in training; all Taowu assignments are participant-disjoint.','subjects':rows,'counts':{name:{'subjects':sum(r['split']==name for r in rows),'controls':sum(r['split']==name and r['label']==0 for r in rows),'parkinson':sum(r['split']==name and r['label']==1 for r in rows)} for name in ('train','validation','test')}}
 (OUT/'split_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps(manifest['counts'],indent=2))
if __name__=='__main__':main()
