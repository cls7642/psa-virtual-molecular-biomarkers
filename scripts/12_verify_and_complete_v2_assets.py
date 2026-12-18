import os
import re
import glob
import requests
import numpy as np
import pandas as pd

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
HANSEN_DIR = os.path.join(BASE_DIR, "ref_data", "hansen_receptors")
CONN_DIR = os.path.join(BASE_DIR, "ref_data", "connectome")
BCB_DIR = os.path.join(BASE_DIR, "ref_data", "tracts_bcb68")
SCHAEFER_INFO_CSV = os.path.join(BASE_DIR, "ref_data", "atlas", "schaefer200_info.csv")

HEADERS = {"User-Agent": "Mozilla/5.0"}


def download_file(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 200:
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


def github_list(repo, path, branch="main"):
    url = f"https://api.github.com/repos/{repo}/contents/{path}?ref={branch}"
    r = requests.get(url, headers=HEADERS, timeout=30)
    return r.json() if r.status_code == 200 else []


def step1_verify_hansen_receptors():
    print("\n================ [1/4] Verifying Hansen 19 PET Receptors (scale200) ================", flush=True)
    r200_path = os.path.join(HANSEN_DIR, "receptor_data_scale200.csv")
    rnames_path = os.path.join(HANSEN_DIR, "receptor_names_pet.npy")

    df = pd.read_csv(r200_path, header=None)
    # Check if first row is header text or numeric
    first_val = str(df.iloc[0, 0])
    try:
        float(first_val)
        has_header = False
    except ValueError:
        has_header = True
        df = pd.read_csv(r200_path)

    rnames = np.load(rnames_path, allow_pickle=True).tolist()
    print(f"  receptor_data_scale200.csv | has_header={has_header} | shape={df.shape} | NaNs={int(df.isna().sum().sum())}", flush=True)
    print(f"  receptor_names_pet.npy ({len(rnames)}): {rnames}", flush=True)

    # Also check one file in scale200/ subfolder to verify exact row count
    s200_files = sorted(glob.glob(os.path.join(HANSEN_DIR, "scale200", "*.csv")))
    if s200_files:
        sample = pd.read_csv(s200_files[0])
        print(f"  scale200/{os.path.basename(s200_files[0])} | shape={sample.shape} | cols={list(sample.columns)[:6]}", flush=True)


def step2_fetch_schaefer_connectome():
    print("\n================ [2/4] Downloading Schaefer Consensus SC & FC Connectome ================", flush=True)
    repo = "netneurolab/hansen_receptors"
    items = github_list(repo, "data/schaefer", branch="main")
    for it in items:
        if not isinstance(it, dict):
            continue
        if it["type"] == "file" and it.get("download_url"):
            dest = os.path.join(CONN_DIR, it["name"])
            download_file(it["download_url"], dest)
            if dest.endswith(".npy"):
                arr = np.load(dest, allow_pickle=True)
                print(f"  [OK] {it['name']} | shape={arr.shape} | dtype={arr.dtype}", flush=True)
        elif it["type"] == "dir":
            sub_items = github_list(repo, it["path"], branch="main")
            cdir = os.path.join(CONN_DIR, it["name"])
            os.makedirs(cdir, exist_ok=True)
            for sit in sub_items:
                if isinstance(sit, dict) and sit.get("download_url"):
                    sdest = os.path.join(cdir, sit["name"])
                    download_file(sit["download_url"], sdest)
                    print(f"  [OK] {it['name']}/{sit['name']}", flush=True)

    # Check if downloaded sc_weighted.npy is 200x200; if not, check hansen_many_networks for Schaefer 200 or 400
    sc_path = os.path.join(CONN_DIR, "sc_weighted.npy")
    need_alt = True
    if os.path.exists(sc_path):
        sc = np.load(sc_path)
        if sc.shape[0] == 200:
            need_alt = False
            print("  [CONFIRMED] Connectome is exact 200x200 Schaefer 200!", flush=True)
        else:
            print(f"  [INFO] hansen_receptors connectome is {sc.shape}, checking netneurolab/hansen_many_networks for Schaefer 200 ...", flush=True)

    if need_alt:
        for repo_alt in ["netneurolab/hansen_many_networks", "netneurolab/bazinet_assortativity"]:
            for p_alt in ["data", "data/schaefer200", "data/connectomes", "data/schaefer"]:
                its = github_list(repo_alt, p_alt, branch="main")
                if not its:
                    its = github_list(repo_alt, p_alt, branch="master")
                if its:
                    names = [x["name"] for x in its if isinstance(x, dict)]
                    print(f"  Found {repo_alt}/{p_alt}: {names[:15]}", flush=True)


def step3_locate_and_fetch_bcb_tracts():
    print("\n================ [3/4] Locating BCBToolKit White-Matter Tracts via tree.txt ================", flush=True)
    tree_url = "https://raw.githubusercontent.com/chrisfoulon/BCBToolKit/master/tree.txt"
    r = requests.get(tree_url, headers=HEADERS, timeout=30)
    if r.status_code == 200:
        lines = r.text.splitlines()
        tract_lines = [ln.strip() for ln in lines if ".nii" in ln.lower() and ("tract" in ln.lower() or "arcuate" in ln.lower() or "slf" in ln.lower() or "fat" in ln.lower() or "uncinate" in ln.lower())]
        print(f"  tree.txt lines: {len(lines)} | matching tract NIfTI entries: {len(tract_lines)}", flush=True)
        for tl in tract_lines[:15]:
            print(f"    {tl}", flush=True)
    else:
        print(f"  [WARN] Could not read tree.txt (HTTP {r.status_code})", flush=True)

    # Also check Tools/extraFiles/Tracts or Tools/libraries/Tracts via GitHub API
    for sub in ["Tools", "Tools/extraFiles", "Tools/libraries"]:
        its = github_list("chrisfoulon/BCBToolKit", sub, branch="master")
        if its:
            print(f"  BCBToolKit/{sub}: {[x['name'] for x in its if isinstance(x, dict)][:15]}", flush=True)


def step4_parse_genlang_giscome_links():
    print("\n================ [4/4] Extracting Direct Download Links from GenLang & GISCOME ================", flush=True)
    for label, url in [
        ("GenLang", "https://www.genlang.org/downloads.html"),
        ("GISCOME", "https://kp4cd.org/node/391"),
    ]:
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            links = sorted(set(re.findall(r'href=["\'](https?://[^"\']+)["\']', r.text)))
            interesting = [
                lk for lk in links
                if any(k in lk.lower() for k in [".gz", ".zip", ".txt", ".tsv", "archive", "mpi.nl", "zenodo", "figshare", "dropbox", "download", "gwas", "giscome", "genlang"])
                and not lk.endswith((".css", ".js", ".png", ".ico"))
            ]
            print(f"  [{label}] Candidate data links ({len(interesting)}):", flush=True)
            for lk in interesting[:12]:
                print(f"    - {lk}", flush=True)
        except Exception as e:
            print(f"  [{label}] Parse error: {e}", flush=True)


if __name__ == "__main__":
    step1_verify_hansen_receptors()
    step2_fetch_schaefer_connectome()
    step3_locate_and_fetch_bcb_tracts()
    step4_parse_genlang_giscome_links()
    print("\n================ Script 12 Completed ================", flush=True)