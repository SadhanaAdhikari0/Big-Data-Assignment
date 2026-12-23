# 01_Code_PySpark — Local & Colab Execution Guide

## Quick Start (Local Machine)
1. Install **OpenJDK 17** and **Python 3.11+**.
2. Place `earthquakes_1900_2026.csv` inside `08_Kaggle_Dataset/earthquakes_1900_2026.csv` (or set `EARTHQUAKE_CSV_PATH`).
3. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # macOS / Linux:      source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Run the complete PySpark pipeline:
   ```bash
   python run_pipeline.py
   ```
   To run against a local Spark Standalone multi-worker cluster (`spark://localhost:7077`):
   ```bash
   SPARK_MASTER=spark://localhost:7077 python run_pipeline.py
   ```
5. Or open `STW7082CEM_Seismic_Hazard_Classification_Sadhana_Adhikari_260102.ipynb` in Jupyter Notebook / Google Colab and run all cells top to bottom.
