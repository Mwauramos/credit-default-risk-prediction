from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from credit_risk.data import load_source
from credit_risk.analysis import run_analysis
raw=load_source(ROOT/"data"/"raw"/"default_of_credit_card_clients.xls")
raw.to_csv(ROOT/"data"/"processed"/"credit_clients.csv",index=False)
result=run_analysis(raw,ROOT)
print("Selected model:",result["metadata"]["model"])
print("Held-out results:",result["metadata"]["test_metrics_threshold_selected"])
print("Report:",ROOT/"reports"/"analysis_report.md")
