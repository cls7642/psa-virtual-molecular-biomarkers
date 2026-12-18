# -*- coding: utf-8 -*-
"""Centralized path configuration for psa-virtual-molecular-biomarkers.

Set environment variables before running any pipeline stage:
  export PSA_PROJECT_DIR=/path/to/psa-virtual-molecular-biomarkers
  export EXTERNAL_DATA_DIR=/path/to/deidentified_external_cohort
"""
import os
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("PSA_PROJECT_DIR", ".")).resolve()
DATA_DIR = PROJECT_DIR / "data"
REF_DATA_DIR = PROJECT_DIR / "ref_data"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
MODELS_DIR = PROJECT_DIR / "models"
EXTERNAL_DATA_DIR = Path(os.environ.get("EXTERNAL_DATA_DIR", str(PROJECT_DIR / "external_data"))).resolve()
