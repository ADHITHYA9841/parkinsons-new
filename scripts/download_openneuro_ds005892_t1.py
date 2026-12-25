"""Download only participant T1-weighted scans and labels from OpenNeuro ds005892."""
from __future__ import annotations
import concurrent.futures, csv, os, time, urllib.request
from pathlib import Path
DATASET_ID = "ds005892"
BASE = f"https://s3.amazonaws.com/openneuro.org/{DATASET_ID}"
DEST = Path(os.environ.get("OPENNEURO_DATA_DIR", r"C:\Users\madhi\AppData\Local\Temp\parkinsons_ds005892"))
def fetch(url: str, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 0: return output.stat().st_size
    tmp = output.with_suffix(output.suffix + ".partial")
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "parkinsons-research-workbench/1.0"})
            with urllib.request.urlopen(request, timeout=180) as response, tmp.open("wb") as stream:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk: break
                    stream.write(chunk)
            tmp.replace(output)
            return output.stat().st_size
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 3: raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")
def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    participants = DEST / "participants.tsv"
    fetch(f"{BASE}/participants.tsv", participants)
    with participants.open(encoding="utf-8", newline="") as stream: rows = list(csv.DictReader(stream, delimiter="\t"))
    jobs = []
    for row in rows:
        subject = row["participant_id"]
        rel = Path(subject) / "anat" / f"{subject}_T1w.nii.gz"
        jobs.append((f"{BASE}/{rel.as_posix()}", DEST / rel, subject))
    total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch, url, path): subject for url, path, subject in jobs}
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            size = future.result(); total += size
            print(f"[{done}/{len(jobs)}] {futures[future]}: {size / 1024 / 1024:.1f} MiB", flush=True)
    print(f"Downloaded {len(jobs)} participant T1 scans; {total / 1024 / 1024:.1f} MiB total; root={DEST}")
if __name__ == "__main__": main()
