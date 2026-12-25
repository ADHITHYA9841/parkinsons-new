from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.data.dataset import file_sha256


def normalize_slice(array: np.ndarray, size: int = 128) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    positive = array[array > 0]
    if array.ndim != 2 or not len(positive):
        raise ValueError("Expected a non-empty 2D MRI slice.")
    low, high = np.percentile(positive, [1, 99])
    if not high > low:
        raise ValueError("MRI slice has no usable intensity range.")
    mask = array > max(0.0, low * 0.1)
    y, x = np.where(mask)
    array = array[y.min():y.max()+1, x.min():x.max()+1]
    scaled = (np.clip((array-low)/(high-low),0,1)*255).astype(np.uint8)
    return np.asarray(Image.fromarray(scaled).resize((size,size),Image.Resampling.BILINEAR))


def select_slices(path: Path) -> np.ndarray:
    volume = np.asarray(nib.as_closest_canonical(nib.load(str(path))).dataobj,dtype=np.float32)
    volume = np.squeeze(volume)
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError(f"Expected finite 3D T1 volume: {path}")
    positive = volume[volume>0]
    if not positive.size:
        raise ValueError(f"Empty volume: {path}")
    threshold = float(np.percentile(positive,15))
    coverage=np.count_nonzero(volume>threshold,axis=(0,1))
    valid=np.flatnonzero(coverage>=coverage.max()*0.35)
    if len(valid)<5:
        raise ValueError(f"Insufficient brain coverage: {path}")
    indexes=[int(round(valid[0]+fraction*(valid[-1]-valid[0]))) for fraction in (.35,.425,.5,.575,.65)]
    return np.stack([normalize_slice(np.rot90(volume[:,:,i])) for i in indexes])


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("archive_root",type=Path,help="Extracted Taowu BIDS dataset root")
    parser.add_argument("--output",type=Path,default=Path("data/external/taowu_pd_mri/processed"))
    args=parser.parse_args()
    source_root=args.archive_root.resolve()
    output=args.output.resolve()
    if not source_root.exists():raise FileNotFoundError(source_root)
    if output.exists():raise FileExistsError(f"Refusing to overwrite {output}")
    candidates=[]
    for path in source_root.rglob("*.nii*"):
        lowered=str(path).lower()
        if any(token in lowered for token in ("/func/","\\func\\","rest","bold","fieldmap","fmap")):continue
        if not any(token in path.name.lower() for token in ("t1w","mprage","t1")):continue
        parts=[part.lower() for part in path.parts]
        subject=next((part for part in path.parts if part.lower().startswith("sub-")),None)
        if not subject:continue
        if any("control" in part for part in parts):label=0
        elif any("patient" in part or "pd" in part for part in parts):label=1
        else:continue
        candidates.append((subject,label,path))
    unique={}
    for subject,label,path in sorted(candidates):
        key=subject.lower()
        if key in unique:
            previous=unique[key]
            choose=lambda p:("t1w" in p.name.lower(),"mprage" in p.name.lower(),-len(p.parts))
            if choose(path)>choose(previous[2]):unique[key]=(subject,label,path)
        else:unique[key]=(subject,label,path)
    if len(unique)<30:raise ValueError(f"Only found {len(unique)} labelled T1 participants; expected about 40. Inspect extracted BIDS paths.")
    subjects=sorted(unique.values())
    output.mkdir(parents=True)
    records=[]
    rng=random.Random(2026)
    for label in (0,1):
        group=[row for row in subjects if row[1]==label]
        rng.shuffle(group)
        for i,(subject,_,path) in enumerate(group):
            slices=select_slices(path)
            out=output/f"taowu_{subject}.npz"
            np.savez_compressed(out,images=slices)
            records.append({"source":"taowu","subject":subject,"label":label,"path":str(out),"sha256":file_sha256(out),"source_path":str(path),"source_sha256":file_sha256(path),"split":"pending"})
    manifest={"source":"Tao Wu Parkinson's disease MRI (CONP Taowu; CC BY-NC-SA)","source_root":str(source_root),"subjects":records,"count_by_label":{"control":sum(r['label']==0 for r in records),"parkinson":sum(r['label']==1 for r in records)},"split_status":"Prepared; merge with project participant cohort and create one fixed group split before training."}
    (output/"taowu_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"participants":len(records),"count_by_label":manifest["count_by_label"],"output":str(output)},indent=2))

if __name__=="__main__":main()
