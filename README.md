# Routine Structural MRI-Derived Virtual Molecular and Contralesional Network Biomarkers for Post-Stroke Aphasia

Official reproducible code repository for:

**Routine structural MRI-derived virtual molecular and contralesional network biomarkers predict post-stroke aphasia phenotypes and recovery across English and Mandarin cohorts**

**Authors:** Linsong Chai, Jinglei Ni, Meifang Tian, Qixiang Zhang, Guangning Zhao, Jia Huang*, and Bingbing Lin*  
*College of Rehabilitation Medicine, Fujian University of Traditional Chinese Medicine, Fuzhou, China*

---

## Overview

This repository implements an end-to-end, pure-CPU structural MRI digital biomarker pipeline for post-stroke aphasia that transforms routine clinical structural MRI into calibrated, cross-linguistically validated, and biologically anchored predictions of aphasia severity, speech fluency, pharmacotherapy vulnerability stratification, and longitudinal recovery:

1. **Structural & Functional Disconnectome Mapping** (`scripts/01`–`06`, `13`, `19`): MNI152 2 mm lesion normalization, Schaefer-200 cortical load, XTRACT-27 left-hemisphere white-matter tractometry, bilateral 14-nucleus subcortical disconnection, whole-brain normative functional lesion-network mapping (FC-LNM), and 5,000-bootstrap dorsal-tract-to-DMN mediation.
2. **Multiscale Neurobiological Decoding** (`scripts/07`–`09`, `14`–`15`, `20`–`21`, `29`): Middle cerebral artery (MCA) vascular residualization with 5,000 Moran spectral randomization (MSR) spatial nulls across Margulies G1, BigBrain histology, ENIGMA MEG six-band power, Neurosynth cognitive terms, 19 Hansen PET neurotransmitter receptor maps (exact nine-system Shapley dominance), Allen Human Brain Atlas (AHBA; 15,633 genes) PLS1, UK Biobank / FinnGen human GWAS alignment, four-confounder-controlled microglial and endothelial marker specificity, and six-donor leave-one-donor-out sensitivity.
3. **Individual Virtual Molecular Biomarkers & Pharmacotherapy Stratification** (`scripts/14`, `15`, `20`, `21`, `29`): Derivation of 21 patient-level virtual molecular biomarkers, leak-free nested 10-fold cross-validation, and six-axis subtype pharmacotherapy ANCOVA stratification.
4. **Pure-CPU Automated Segmentation & External Validation** (`scripts/35`, `36`): Automated 3D lesion segmentation via pre-trained DKFZ ATLAS v2.0 nnU-Net v2 (`fold_all`, CPU-only, TTA disabled), lesion-masked CFM-SyN MNI152 2 mm registration, intracranial parenchyma cleaning, zero-shot cross-linguistic transfer, in-vivo resting-state fMRI DMN hub replication, and longitudinal aphasia quotient recovery modeling.
5. **TRIPOD+AI Clinical Deployment Audit** (`scripts/40`): Probability calibration (Brier, BSS, quantile-binned ECE, CITL, calibration slope, Spiegelhalter test) with TRIPOD Level 1 single-intercept recalibration, decision curve analysis (net benefit and net unnecessary interventions avoided), demographic and stroke-phase algorithmic fairness auditing, and pure-CPU runtime benchmarking.
6. **Publication Figure Generation** (`scripts/25`–`28`, `37`, `40`): Scripts reproducing all 6 main figures and 4 supplementary figures at 600 dpi RGB PNG and editable vector PDF.

---

## Public Reference Datasets & Pre-Trained Weights

No patient-level neuroimaging or clinical records are distributed in this repository. All discovery and reference datasets are publicly accessible:

| Resource | Purpose | Access Link / Identifier |
| :--- | :--- | :--- |
| **Aphasia Recovery Cohort (ARC)** | US chronic discovery cohort (*N* = 220) | OpenNeuro `ds004884` (`https://doi.org/10.18112/openneuro.ds004884.v1.0.2`) |
| **ENIGMA Toolbox & HCP Connectomes** | Normative SC/FC matrices & MEG maps | `https://enigma-toolbox.readthedocs.io` |
| **Hansen PET Receptor Atlas** | 19 normative neurotransmitter PET maps | `https://github.com/netneurolab/hansen_receptors` |
| **Allen Human Brain Atlas (AHBA)** | Whole-cortex microarray expression (15,633 genes) | `https://human.brain-map.org` (processed via `abagen`) |
| **UK Biobank & FinnGen R13 GWAS** | PheCode 292.1 & negative-control GWAS | `https://pheweb.org/UKB-TOPMed` & `https://www.finngen.fi/en/access_results` |
| **DKFZ ATLAS v2.0 nnU-Net v2** | Pure-CPU 3D stroke lesion segmentation | `https://huggingface.co/MIC-DKFZ/nnUNet_atlas2022-stroke` |

---

## Installation & Quick Start

### 1. Environment Setup (Python 3.11, CPU-Only)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Workspace Environment Variables

```bash
# Linux/macOS
export PSA_PROJECT_DIR=/path/to/psa-virtual-molecular-biomarkers
export EXTERNAL_DATA_DIR=/path/to/external_cohort   # optional, for external validation

# Windows PowerShell
$env:PSA_PROJECT_DIR = "C:\path	o\psa-virtual-molecular-biomarkers"
```

### 3. Execution Order

```bash
# Stage 1: Discovery preprocessing, MNI registration, RLSM, and transcriptomics
python scripts/01_prep_qc_and_ahba.py
python scripts/02_register_arc_to_mni.py
python scripts/04_prep_gwas_genes_and_tracts.py
python scripts/05_prep_spatial_nulls_and_genesets.py
python scripts/06_extract_lesion_features_and_lsm.py
python scripts/07_spatial_transcriptomics_and_enrichment.py
python scripts/09_stress_test_microglia_and_dualstream.py

# Stage 2: Normative connectomes, XTRACT-27, 19-receptor PET, multiscale decoding & reconciliation
python scripts/11_fetch_upgrade_resources.py
python scripts/13_upgrade_v2_receptors_connectome_xtract.py
python scripts/14_validate_v2_receptors_ahba_and_fix_cv.py
python scripts/15_deep_decode_dominance_pls_and_table1.py
python scripts/19_deep_expansion_subcortical_resilience_biotypes_multiscale.py
python scripts/20_complete_multiscale_meg_neurosynth_pharma_lodo.py
python scripts/21_pharma_stats_and_ahba_lodo.py
python scripts/29_audit_and_reconcile_tables.py

# Stage 3: Pure-CPU external segmentation, cleaning & zero-shot/in-vivo validation
python scripts/35_run_batch79_dl_lesion_pipeline.py
python scripts/36_clean_and_run_chinese_external_validation.py

# Stage 4: TRIPOD+AI calibration, DCA, fairness & pure-CPU runtime audit (+ Main Figure 6)
python scripts/40_tripod_ai_calibration_dca_fairness_audit.py

# Stage 5: Publication figures (Main Figures 1-5 & Supplementary Figures S1-S4)
python scripts/25_redesign_fig1_nature_style.py
python scripts/26_redesign_fig2_nature_style.py
python scripts/27_redesign_fig3_nature_style.py
python scripts/28_redesign_figs4to7_nature_style.py
python scripts/37_generate_external_validation_figures_and_tables.py
```

---

## Pure-CPU Deployment Benchmark

Benchmarked across *N* = 69 freshly timed clinical 3D T1-weighted MRI scans on standard consumer hardware without a dedicated GPU (**Intel Core Ultra 5 125H, 18 logical cores, 15.5 GB RAM, zero GPU**):

| Pipeline Stage | Median (IQR) | Mean ± s.d. |
| :--- | :--- | :--- |
| Affine 1 mm MNI Registration (ANTsPy) | 11.10 (9.00–18.12) s | 13.46 ± 5.03 s |
| DKFZ ATLAS v2.0 nnU-Net v2 Segmentation (`fold_all`, CPU, TTA off) | 85.00 (79.30–113.40) s | 92.20 ± 17.26 s |
| Lesion-Masked CFM-SyN 2 mm Registration (ANTsPy) | 4.45 (4.10–7.70) s | 5.65 ± 1.76 s |
| **End-to-End Imaging Pipeline Total** | **102.70 (93.10–138.90) s** | **110.78 ± 22.98 s** |
| **Frozen Ridge + Logistic Model Inference (Single Case)** | **~0.001 s** | **1.038 ms (200-run avg)** |

---

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@article{chai2026psa_virtual_molecular,
  title   = {Routine structural MRI-derived virtual molecular and contralesional network biomarkers predict post-stroke aphasia phenotypes and recovery across English and Mandarin cohorts},
  author  = {Chai, Linsong and Ni, Jinglei and Tian, Meifang and Zhang, Qixiang and Zhao, Guangning and Huang, Jia and Lin, Bingbing},
  journal = {npj Digital Medicine},
  year    = {2026},
  note    = {Manuscript under review; DOI to be added upon publication}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
