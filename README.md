# STW7082CEM: Global and Himalayan Seismic Hazard Analysis and Earthquake Severity Prediction (1900–2026)

**Author:** Sadhana Adhikari (Softwarica ID: `260102`)  
**Module:** STW7082CEM — Big Data Management and Data Visualisation  
**Supervisor:** Mr. Siddhartha Neupane  
**Stack:** Apache Spark `3.5.3` (`PySpark MLlib`), OpenJDK `17`, Python `3.11`, Jupyter, Tableau Public `2026.3`

---

## Repository Structure

- `01_Code_PySpark/` — Interactive notebook (`STW7082CEM_Seismic_Hazard_Classification_Sadhana_Adhikari_260102.ipynb`), CLI runner (`run_pipeline.py`), `requirements.txt`, and run instructions
- `02_Documentation_Submission/` — Final APA 7 report (`Sadhana_Adhikari_260102.docx` & `.pdf`) and coursework proposal (`STW7082CEM_Proposal_Sadhana_Adhikari_260102.docx` & `.pdf`)
- `03_Tableau_Public_Direct_Import/` — Pre-wired workbook (`STW7082CEM_Seismic_Hazard_Tableau_Workbook.twb` with 3 dashboards & 15 views `V01`–`V15`), 12 PySpark-exported CSVs (`tableau_exports/`), and `Tableau_Public_15_Visualisations_Guide_Sadhana_Adhikari.docx`
- `04_Output_Figures/` — All 24 report figures (`fig00_system_architecture.png` to `fig23_ml_classification_diagnostics_dashboard.png`)
- `05_Execution_Logs_and_Benchmark/` — Verified execution log, `data_quality_audit.json`, `model_comparison_metrics.csv`, `feature_importance.csv`, and `class_error_diagnostics.csv`
- `07_Coursework_Requirements & Sample_Provided/` — Module brief and reference samples

---

## 1. Prerequisites

1. **Java (OpenJDK 17):** Required by Apache Spark `3.5.3`. Verify with `java -version`.
2. **Python 3.11+:** Install packages via `pip install -r 01_Code_PySpark/requirements.txt`.
3. **Dataset (`earthquakes_1900_2026.csv`):** Download from Kaggle:
   - `https://www.kaggle.com/datasets/darkmatternet/global-earthquake-history-1m-since-1900`
   Place the CSV in `08_Kaggle_Dataset/earthquakes_1900_2026.csv` or set `EARTHQUAKE_CSV_PATH`.

## 2. Running Locally

```bash
cd 01_Code_PySpark
python run_pipeline.py
```

## 3. Opening in Tableau Public

1. Open **Tableau Public Desktop**.
2. Open `03_Tableau_Public_Direct_Import/STW7082CEM_Seismic_Hazard_Tableau_Workbook.twb`.
3. If prompted for data sources, point to `03_Tableau_Public_Direct_Import/tableau_exports/`.
4. All 15 visualisations (`V01`–`V15`) and 3 interactive dashboards load directly from the 12 PySpark-exported CSVs.
