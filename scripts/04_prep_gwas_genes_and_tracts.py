import os
import time
import xml.etree.ElementTree as ET
import requests
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.stats import norm

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
GWAS_DIR = os.path.join(BASE_DIR, "ref_data", "gwas")
TRACT_DIR = os.path.join(BASE_DIR, "ref_data", "tracts")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
OUT_GWAS_DIR = os.path.join(OUT_DIR, "gwas_genes")
AHBA_LH_CSV = os.path.join(OUT_DIR, "ahba_schaefer200_LH100.csv")
REG_LOG_CSV = os.path.join(OUT_DIR, "registration_log.csv")

os.makedirs(TRACT_DIR, exist_ok=True)
os.makedirs(OUT_GWAS_DIR, exist_ok=True)


def download_jhu_tracts():
    print("\n================ [1/2] Downloading JHU White-Matter Tractography Atlas (2mm) ================", flush=True)
    base_url = "https://git.fmrib.ox.ac.uk/fsl/data_atlases/-/raw/FSL6-0-1"
    files = [
        (f"{base_url}/JHU/JHU-ICBM-tracts-prob-2mm.nii.gz", os.path.join(TRACT_DIR, "JHU-ICBM-tracts-prob-2mm.nii.gz"), True),
        (f"{base_url}/JHU/JHU-ICBM-tracts-maxprob-thr25-2mm.nii.gz", os.path.join(TRACT_DIR, "JHU-ICBM-tracts-maxprob-thr25-2mm.nii.gz"), True),
        (f"{base_url}/JHU-tracts.xml", os.path.join(TRACT_DIR, "JHU-tracts.xml"), False),
    ]

    for url, dest, is_gzip in files:
        need_dl = True
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            if not is_gzip:
                need_dl = False
            else:
                with open(dest, "rb") as f:
                    if f.read(2) == b"\x1f\x8b":
                        need_dl = False
        if not need_dl:
            print(f"  [SKIP] Valid file exists: {os.path.basename(dest)}", flush=True)
            continue

        try:
            print(f"  [DOWN] {os.path.basename(dest)} ...", flush=True)
            r = requests.get(url, stream=True, timeout=120, allow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
            if is_gzip:
                with open(tmp, "rb") as f:
                    magic = f.read(2)
                if magic != b"\x1f\x8b":
                    print(f"  [WARN] Downloaded file is not gzip (likely LFS pointer): {os.path.basename(dest)}", flush=True)
                    os.remove(tmp)
                    continue
            os.replace(tmp, dest)
            print(f"  [DONE] {os.path.basename(dest)} ({os.path.getsize(dest) / 1e6:.2f} MB)", flush=True)
        except Exception as e:
            print(f"  [WARN] Failed to download {os.path.basename(dest)}: {e}", flush=True)

    prob_path = os.path.join(TRACT_DIR, "JHU-ICBM-tracts-prob-2mm.nii.gz")
    xml_path = os.path.join(TRACT_DIR, "JHU-tracts.xml")
    if os.path.exists(prob_path):
        img = nib.load(prob_path)
        zooms = tuple(round(float(z), 2) for z in img.header.get_zooms()[:3])
        print(f"  [OK] JHU prob atlas verified: shape={img.shape}, zooms={zooms}", flush=True)
    if os.path.exists(xml_path):
        try:
            root = ET.parse(xml_path).getroot()
            rows = []
            for lab in root.findall(".//label"):
                idx = int(lab.attrib.get("index", -1))
                name = (lab.text or "").strip()
                rows.append({"tract_index_0based": idx, "tract_index_1based": idx + 1, "tract_name": name})
            if rows:
                lab_csv = os.path.join(TRACT_DIR, "jhu_tracts_labels.csv")
                pd.DataFrame(rows).sort_values("tract_index_0based").to_csv(lab_csv, index=False)
                print(f"  [OK] Parsed {len(rows)} JHU tract labels -> {lab_csv}", flush=True)
        except Exception as e:
            print(f"  [WARN] Could not parse JHU XML: {e}", flush=True)


def process_single_gwas(trait_key, gwas_path, af_col, has_mlogp, ahba_genes, ahba_set):
    out_csv = os.path.join(OUT_GWAS_DIR, f"gene_scores_{trait_key}.csv")
    if os.path.exists(out_csv) and os.path.getsize(out_csv) > 10000:
        df_ex = pd.read_csv(out_csv)
        n_mapped = int((df_ex["n_snps"] > 0).sum())
        print(f"  [SKIP] {trait_key}: already processed ({n_mapped}/{len(ahba_genes)} AHBA genes mapped)", flush=True)
        return df_ex

    print(f"\n  [START] Streaming {trait_key} ({os.path.basename(gwas_path)}) ...", flush=True)
    t0 = time.time()

    usecols = ["nearest_genes", "pval", "beta", "sebeta", af_col, "rsids"]
    if has_mlogp:
        usecols.append("mlogp")

    # Accumulators keyed by gene symbol
    acc_n = {}
    acc_cauchy = {}
    acc_best_mlogp = {}
    acc_min_p = {}
    acc_max_z = {}
    acc_lead_rsid = {}
    acc_lead_beta = {}
    acc_lead_se = {}

    total_rows = 0
    kept_pairs = 0
    chunk_idx = 0

    reader = pd.read_csv(
        gwas_path,
        sep="\t",
        compression="gzip",
        usecols=usecols,
        dtype={"nearest_genes": str, "rsids": str},
        na_values=["NA", "NaN", ""],
        chunksize=500_000,
    )

    for chunk in reader:
        chunk_idx += 1
        total_rows += len(chunk)

        # Filter valid MAF >= 0.01 and non-missing nearest_genes
        af = pd.to_numeric(chunk[af_col], errors="coerce").to_numpy(dtype=np.float64)
        pval = pd.to_numeric(chunk["pval"], errors="coerce").to_numpy(dtype=np.float64)
        beta = pd.to_numeric(chunk["beta"], errors="coerce").to_numpy(dtype=np.float64)
        se = pd.to_numeric(chunk["sebeta"], errors="coerce").to_numpy(dtype=np.float64)

        valid_mask = (
            chunk["nearest_genes"].notna().to_numpy()
            & np.isfinite(af) & (af >= 0.01) & (af <= 0.99)
            & np.isfinite(pval) & (pval >= 0.0) & (pval <= 1.0)
            & np.isfinite(beta) & np.isfinite(se) & (se > 0.0)
        )
        if not np.any(valid_mask):
            continue

        sub = pd.DataFrame({
            "gene": chunk["nearest_genes"].to_numpy()[valid_mask],
            "pval": pval[valid_mask],
            "beta": beta[valid_mask],
            "se": se[valid_mask],
            "rsid": chunk["rsids"].fillna("").to_numpy()[valid_mask],
        })
        if has_mlogp:
            mlogp_raw = pd.to_numeric(chunk["mlogp"], errors="coerce").to_numpy(dtype=np.float64)[valid_mask]
            sub["mlogp"] = mlogp_raw

        # Fast split only on rows with comma-separated genes
        has_comma = sub["gene"].str.contains(",", regex=False, na=False)
        sub_single = sub.loc[~has_comma]
        sub_single = sub_single.loc[sub_single["gene"].isin(ahba_set)]

        if has_comma.any():
            sub_multi = sub.loc[has_comma].copy()
            sub_multi["gene"] = sub_multi["gene"].str.split(",")
            sub_multi = sub_multi.explode("gene")
            sub_multi["gene"] = sub_multi["gene"].str.strip()
            sub_multi = sub_multi.loc[sub_multi["gene"].isin(ahba_set)]
            sub = pd.concat([sub_single, sub_multi], ignore_index=True)
        else:
            sub = sub_single.reset_index(drop=True)

        if len(sub) == 0:
            continue

        kept_pairs += len(sub)

        p = sub["pval"].to_numpy(dtype=np.float64)
        if has_mlogp:
            mlp = sub["mlogp"].to_numpy(dtype=np.float64)
            bad_mlp = ~np.isfinite(mlp)
            if np.any(bad_mlp):
                mlp[bad_mlp] = -np.log10(np.clip(p[bad_mlp], 1e-300, 1.0))
        else:
            mlp = -np.log10(np.clip(p, 1e-300, 1.0))
        mlp = np.clip(mlp, 0.0, 300.0)

        # Cauchy transform for ACAT (asymptotic form for p < 1e-15 prevents tan overflow)
        cauchy_val = np.empty_like(p)
        small = (p < 1e-15) | (mlp > 15.0)
        if np.any(small):
            cauchy_val[small] = np.power(10.0, mlp[small]) / np.pi
        if np.any(~small):
            p_safe = np.minimum(p[~small], 1.0 - 1e-15)
            cauchy_val[~small] = np.tan((0.5 - p_safe) * np.pi)

        abs_z = np.abs(sub["beta"].to_numpy(dtype=np.float64) / sub["se"].to_numpy(dtype=np.float64))

        sub["mlp"] = mlp
        sub["cauchy"] = cauchy_val
        sub["abs_z"] = abs_z

        grp = sub.groupby("gene", sort=False)
        agg = grp.agg(
            n=("cauchy", "size"),
            csum=("cauchy", "sum"),
            max_z=("abs_z", "max"),
        )
        best_idx = grp["mlp"].idxmax()
        best_rows = sub.loc[best_idx, ["gene", "mlp", "pval", "rsid", "beta", "se"]].set_index("gene")

        for g, row in agg.iterrows():
            n_c = int(row["n"])
            cs_c = float(row["csum"])
            mz_c = float(row["max_z"])
            b = best_rows.loc[g]
            mlp_c = float(b["mlp"])
            p_c = float(b["pval"])

            if g not in acc_n:
                acc_n[g] = n_c
                acc_cauchy[g] = cs_c
                acc_max_z[g] = mz_c
                acc_best_mlogp[g] = mlp_c
                acc_min_p[g] = p_c if p_c > 0 else float(10.0 ** (-mlp_c))
                acc_lead_rsid[g] = str(b["rsid"])
                acc_lead_beta[g] = float(b["beta"])
                acc_lead_se[g] = float(b["se"])
            else:
                acc_n[g] += n_c
                acc_cauchy[g] += cs_c
                if mz_c > acc_max_z[g]:
                    acc_max_z[g] = mz_c
                if mlp_c > acc_best_mlogp[g]:
                    acc_best_mlogp[g] = mlp_c
                    acc_min_p[g] = p_c if p_c > 0 else float(10.0 ** (-mlp_c))
                    acc_lead_rsid[g] = str(b["rsid"])
                    acc_lead_beta[g] = float(b["beta"])
                    acc_lead_se[g] = float(b["se"])

        if chunk_idx % 10 == 0:
            print(f"    ... scanned {total_rows / 1e6:.1f}M variants ({len(acc_n)} AHBA genes hit, {time.time() - t0:.0f}s)", flush=True)

    # Assemble full 15,633-gene table in exact AHBA column order
    records = []
    for g in ahba_genes:
        k = acc_n.get(g, 0)
        if k == 0:
            records.append({
                "gene_symbol": g,
                "n_snps": 0,
                "acat_p": np.nan,
                "acat_z": np.nan,
                "min_p": np.nan,
                "best_mlogp": np.nan,
                "max_abs_z": np.nan,
                "lead_rsid": "",
                "lead_beta": np.nan,
                "lead_se": np.nan,
            })
        else:
            T = acc_cauchy[g] / float(k)
            if T > 1e12:
                ap = (1.0 / T) / np.pi
            elif T < -1e12:
                ap = 1.0 - (1.0 / abs(T)) / np.pi
            else:
                ap = 0.5 - np.arctan(T) / np.pi
            ap = float(np.clip(ap, 1e-300, 1.0 - 1e-15))
            az = float(norm.isf(ap))
            records.append({
                "gene_symbol": g,
                "n_snps": k,
                "acat_p": ap,
                "acat_z": az,
                "min_p": acc_min_p[g],
                "best_mlogp": acc_best_mlogp[g],
                "max_abs_z": acc_max_z[g],
                "lead_rsid": acc_lead_rsid[g],
                "lead_beta": acc_lead_beta[g],
                "lead_se": acc_lead_se[g],
            })

    out_df = pd.DataFrame(records)
    out_df.to_csv(out_csv, index=False)
    elapsed = time.time() - t0
    n_mapped = int((out_df["n_snps"] > 0).sum())
    n_sig05 = int((out_df["acat_p"] < 0.05).sum())
    n_gws = int((out_df["acat_p"] < (0.05 / max(n_mapped, 1))).sum())
    top5 = out_df.dropna(subset=["acat_p"]).nsmallest(5, "acat_p")[["gene_symbol", "n_snps", "acat_p", "acat_z"]]
    print(f"  [DONE] {trait_key} | {total_rows / 1e6:.2f}M rows in {elapsed:.1f}s | Mapped: {n_mapped}/{len(ahba_genes)} | P<0.05: {n_sig05} | Bonf-sig: {n_gws}", flush=True)
    print("    Top 5 genes:\n" + top5.to_string(index=False), flush=True)
    return out_df


def build_all_gwas_gene_tables():
    print("\n================ [2/2] Streaming GWAS Summary Stats to AHBA Gene-Level ACAT Scores ================", flush=True)
    ahba_genes = list(pd.read_csv(AHBA_LH_CSV, nrows=1, index_col=0).columns)
    ahba_set = set(ahba_genes)
    print(f"  Target AHBA gene panel: {len(ahba_genes)} genes", flush=True)

    gwas_specs = [
        ("UKB_292_1_aphasia", os.path.join(GWAS_DIR, "UKB_TOPMed_PheCode_292.1_aphasia_speech.tsv.gz"), "af", False),
        ("FG_R13_I9_SEQULAE", os.path.join(GWAS_DIR, "finngen_R13_I9_SEQULAE.gz"), "af_alt", True),
        ("FG_R13_I9_STR", os.path.join(GWAS_DIR, "finngen_R13_I9_STR.gz"), "af_alt", True),
        ("FG_R13_KRA_SPEECH", os.path.join(GWAS_DIR, "finngen_R13_KRA_PSY_SPEELING_EXMORE.gz"), "af_alt", True),
    ]

    merged = pd.DataFrame({"gene_symbol": ahba_genes})
    for key, path, af_col, has_mlogp in gwas_specs:
        if not os.path.exists(path):
            print(f"  [WARN] Missing GWAS file: {path}", flush=True)
            continue
        gdf = process_single_gwas(key, path, af_col, has_mlogp, ahba_genes, ahba_set)
        merged[f"{key}_n_snps"] = gdf["n_snps"].values
        merged[f"{key}_acat_p"] = gdf["acat_p"].values
        merged[f"{key}_acat_z"] = gdf["acat_z"].values
        merged[f"{key}_min_p"] = gdf["min_p"].values

    merged_csv = os.path.join(OUT_GWAS_DIR, "gwas_gene_scores_AHBA15633_merged.csv")
    merged.to_csv(merged_csv, index=False)
    print(f"\n[ALL DONE] Merged 4-trait gene score matrix saved to: {merged_csv} (shape: {merged.shape})", flush=True)


if __name__ == "__main__":
    download_jhu_tracts()
    build_all_gwas_gene_tables()
    if os.path.exists(REG_LOG_CSV):
        rlog = pd.read_csv(REG_LOG_CSV)
        print(f"\n[ARC Reg Status] Done: {len(rlog)} / 228 | OK: {int((rlog['status'] == 'OK').sum())} | Err: {int((rlog['status'] != 'OK').sum())}", flush=True)