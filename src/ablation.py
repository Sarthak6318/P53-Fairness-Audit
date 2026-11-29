import pandas as pd
from .common import path
from .evaluate import calc

def main():
    balanced_path=path('data/processed/predictions.csv')
    full_path=path('data/processed/full_adult_predictions.csv')
    if not balanced_path.exists() or not full_path.exists():
        raise SystemExit('First run balanced inference, then: python -m src.prepare_subset --full-adult; python -m src.run_inference --manifest data/processed/full_adult_manifest.csv --output data/processed/full_adult_predictions.csv')
    b=pd.read_csv(balanced_path); u=pd.read_csv(full_path)
    rows=[]
    for model in ['fairface','deepface']:
        for sample_name,d in [('balanced',b),('unbalanced_adult',u)]:
            if d[f'{model}_prediction'].isna().any(): raise SystemExit(f'Missing {model} predictions in {sample_name}')
            rows.append({'model':model,'sample':sample_name,**calc(d.reference_gender,d[f'{model}_prediction'])})
    out=path('results/tables'); out.mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(rows); result.to_csv(out/'ablation_balanced_vs_unbalanced.csv',index=False)
    print(result.to_string(index=False))
if __name__=='__main__': main()
