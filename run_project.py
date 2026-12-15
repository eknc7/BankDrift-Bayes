import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.data.load_data import load_dataset
from src.analysis.statistical_analysis import analyze
from src.models.train_models import train
from src.evaluation.evaluate_models import evaluate
from src.visualization.create_figures import create_figures


def main():
    reports=ROOT/"reports"; tables=reports/"tables"; figures=reports/"figures"
    tables.mkdir(parents=True,exist_ok=True); figures.mkdir(parents=True,exist_ok=True)
    data=load_dataset()
    processed=ROOT/"data"/"processed"; processed.mkdir(parents=True,exist_ok=True)
    data.to_csv(processed/"bank_marketing_analysis_ready.csv",index=False,sep=";",encoding="utf-8-sig")
    profile={"rows":len(data),"columns":len(data.columns),"column_names":data.columns.tolist(),
             "dtypes":{k:str(v) for k,v in data.dtypes.items()},"missing":data.isna().sum().to_dict(),
             "duplicate_rows":int(data.duplicated().sum()),"source_filename":"bank-additional-full.csv",
             "target_column":"y","excluded_post_outcome_feature":"duration"}
    (reports/"data_profile.json").write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding="utf-8")
    stats_result=analyze(data,tables)
    trained=train(data,ROOT/"models")
    model_result=evaluate(trained,tables)
    create_figures(data,stats_result,model_result,trained,figures)
    combined={"data_profile":profile,"statistics":stats_result,
              "model_selection":{k:v for k,v in trained.items() if not k.startswith("_")},
              "model_evaluation":{k:v for k,v in model_result.items() if not k.startswith("_")}}
    (reports/"analysis_results.json").write_text(json.dumps(combined,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    print(json.dumps({"rows":profile["rows"],"columns":profile["columns"],
                      "selected_random":model_result["selected_model_by_validation_pr_auc"],
                      "selected_temporal":model_result["temporal_selected_model_by_validation_pr_auc"],
                      "prior_shift":stats_result["temporal_drift"]["prior_shift_early_vs_late"]},ensure_ascii=False,indent=2))


if __name__=="__main__": main()
