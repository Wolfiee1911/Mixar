# Mixar 3D Assignment – Mesh Normalization, Quantization, and Error Analysis

## Contents
- `main.py` — full preprocessing pipeline
- `meshes/` — input .obj files
- `output/` — normalized, quantized, and reconstructed meshes with plots
- `stats_overview.csv` — vertex statistics
- `summary_results.csv` — error metrics summary

## How to Run
```bash
conda activate mixar_env
python main.py --input meshes --out output --bins 1024