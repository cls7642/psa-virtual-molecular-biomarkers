import os
import glob
import json
import subprocess
import requests
import pandas as pd

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
HANSEN_DIR = os.path.join(BASE_DIR, "ref_data", "hansen_receptors")
CONN_DIR = os.path.join(BASE_DIR, "ref_data", "connectome")
BCB_DIR = os.path.join(BASE_DIR, "ref_data", "tracts_bcb68")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "upgrade_v2")

os.makedirs(HANSEN_DIR, exist_ok=True)
os.makedirs(CONN_DIR, exist_ok=True)
os.makedirs(BCB_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0"}


def inspect_arc_subscores():
    print("\n================ [1/4] Checking ARC (ds004884) for WAB Subscores & Extra Phenotypes ================", flush=True)
    # 1. Local search for any tsv/csv/json files in ARC folder
    arc_dirs = [
        d for d in glob.glob(os.path.join(BASE_DIR, "*"))
        if os.path.isdir(d) and ("004884" in os.path.basename(d) or "ARC" in os.path.basename(d).upper())
    ]
    if arc_dirs:
        arc_dir = arc_dirs[0]
        print(f"  Local ARC folder: {arc_dir}", flush=True)
        ptsv = os.path.join(arc_dir, "participants.tsv")
        if os.path.exists(ptsv):
            df = pd.read_csv(ptsv, sep="\t")
            print(f"  Local participants.tsv shape={df.shape} | ALL columns ({len(df.columns)}):", flush=True)
            print(f"    {list(df.columns)}", flush=True)
        # Check for phenotype/ or extra tsv/csv files at top 2 levels
        extra_files = []
        for pat in ["*.tsv", "*.csv", "*/*.tsv", "*/*.csv"]:
            extra_files.extend(glob.glob(os.path.join(arc_dir, pat)))
        extra_files = sorted(set(extra_files))
        print(f"  Local top-level tabular files ({len(extra_files)}):", flush=True)
        for ef in extra_files[:20]:
            print(f"    - {os.path.relpath(ef, arc_dir)}", flush=True)

    # 2. Check OpenNeuro S3 top-level & phenotype/ folder
    print("\n  Checking OpenNeuro S3 (s3://openneuro.org/ds004884/) ...", flush=True)
    for prefix in ["", "phenotype/", "derivatives/"]:
        cmd = ["aws", "s3", "ls", "--no-sign-request", f"s3://openneuro.org/ds004884/{prefix}"]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if lines:
                print(f"  S3 ds004884/{prefix} ({len(lines)} entries, showing first 15):", flush=True)
                for ln in lines[:15]:
                    if not ln.endswith("/") or "sub-" not in ln:
                        print(f"    {ln}", flush=True)
        except Exception as e:
            print(f"  [WARN] S3 check failed for {prefix}: {e}", flush=True)


def github_list_files(repo, path, branch="main"):
    url = f"https://api.github.com/repos/{repo}/contents/{path}?ref={branch}"
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return []
    return r.json()


def download_file(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 500:
        return True
    r = requests.get(url, headers=HEADERS, stream=True, timeout=120)
    r.raise_for_status()
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
    os.replace(tmp, dest)
    return True


def fetch_hansen_receptors_and_connectome():
    print("\n================ [2/4] Fetching Hansen 19 PET Receptors & Schaefer Connectome ================", flush=True)
    repo = "netneurolab/hansen_receptors"

    # Inspect key folders in hansen_receptors
    for folder in ["data/PET_parcellated", "data/schaefer", "results", "data"]:
        items = github_list_files(repo, folder, branch="main")
        names = [it["name"] for it in items if isinstance(it, dict)]
        print(f"  GitHub {repo}/{folder}: {names[:15]}", flush=True)

        if folder == "data/PET_parcellated":
            # Look for scale200 files or subfolder
            for it in items:
                if not isinstance(it, dict):
                    continue
                nm = it["name"]
                if it["type"] == "dir" and ("200" in nm or "scale200" in nm.lower()):
                    sub_items = github_list_files(repo, it["path"], branch="main")
                    sub_dir = os.path.join(HANSEN_DIR, nm)
                    os.makedirs(sub_dir, exist_ok=True)
                    print(f"    Downloading {len(sub_items)} files from {it['path']} ...", flush=True)
                    ok = 0
                    for sit in sub_items:
                        if sit.get("download_url"):
                            download_file(sit["download_url"], os.path.join(sub_dir, sit["name"]))
                            ok += 1
                    print(f"    [DONE] Downloaded {ok} PET parcellated files -> {sub_dir}", flush=True)
                elif it["type"] == "file" and "200" in nm and it.get("download_url"):
                    download_file(it["download_url"], os.path.join(HANSEN_DIR, nm))
                    print(f"    [DONE] {nm}", flush=True)

        elif folder == "results":
            for it in items:
                if isinstance(it, dict) and it["type"] == "file" and ("200" in it["name"] or "receptor" in it["name"].lower()):
                    if it.get("download_url"):
                        download_file(it["download_url"], os.path.join(HANSEN_DIR, it["name"]))
                        print(f"    [DONE] results/{it['name']}", flush=True)

        elif folder == "data":
            for it in items:
                if isinstance(it, dict) and it["type"] == "file" and "receptor_names" in it["name"].lower():
                    if it.get("download_url"):
                        download_file(it["download_url"], os.path.join(HANSEN_DIR, it["name"]))
                        print(f"    [DONE] data/{it['name']}", flush=True)

        elif folder == "data/schaefer":
            # Download Schaefer 200 consensus SC / FC connectome files
            for it in items:
                if not isinstance(it, dict):
                    continue
                nm = it["name"]
                if it["type"] == "dir" and "200" in nm:
                    sub_items = github_list_files(repo, it["path"], branch="main")
                    for sit in sub_items:
                        if sit.get("download_url"):
                            download_file(sit["download_url"], os.path.join(CONN_DIR, sit["name"]))
                            print(f"    [DONE] connectome/{sit['name']}", flush=True)
                elif it["type"] == "file" and ("200" in nm or "schaefer" in nm.lower()) and it.get("download_url"):
                    download_file(it["download_url"], os.path.join(CONN_DIR, nm))
                    print(f"    [DONE] connectome/{nm}", flush=True)


def check_bcb_68_tracts():
    print("\n================ [3/4] Checking BCBToolKit 68 White-Matter Tracts on GitHub ================", flush=True)
    repo = "chrisfoulon/BCBToolKit"
    for br in ["master", "main"]:
        root_items = github_list_files(repo, "", branch=br)
        if root_items:
            print(f"  BCBToolKit ({br}) root: {[it['name'] for it in root_items[:15]]}", flush=True)
            for cand in ["Tracts", "Tools/extraFiles/Tracts", "ExtraFiles/Tracts"]:
                t_items = github_list_files(repo, cand, branch=br)
                if t_items:
                    nii_items = [it for it in t_items if isinstance(it, dict) and it["name"].endswith((".nii", ".nii.gz"))]
                    print(f"  Found {len(nii_items)} tract NIfTIs in {cand}! Downloading ...", flush=True)
                    ok = 0
                    for it in nii_items:
                        if it.get("download_url"):
                            try:
                                download_file(it["download_url"], os.path.join(BCB_DIR, it["name"]))
                                ok += 1
                            except Exception as e:
                                print(f"    [WARN] {it['name']}: {e}", flush=True)
                    print(f"  [DONE] Downloaded {ok}/{len(nii_items)} BCB 68-tract NIfTIs -> {BCB_DIR}", flush=True)
                    return
            break


def check_genlang_and_giscome_links():
    print("\n================ [4/4] Checking GenLang & GISCOME Public Download Pages ================", flush=True)
    for name, url in [
        ("GenLang (Eising 2022 PNAS)", "https://www.genlang.org/downloads.html"),
        ("GISCOME (Soderholm 2019 Neurology)", "https://kp4cd.org/node/391"),
    ]:
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            print(f"  [{name}] HTTP {r.status_code} | URL: {url}", flush=True)
        except Exception as e:
            print(f"  [{name}] Check failed: {e}", flush=True)


if __name__ == "__main__":
    inspect_arc_subscores()
    fetch_hansen_receptors_and_connectome()
    check_bcb_68_tracts()
    check_genlang_and_giscome_links()
    print("\n================ Script 11 Completed ================", flush=True)