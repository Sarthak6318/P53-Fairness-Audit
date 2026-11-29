import argparse
import numpy as np,pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.contingency_tables import mcnemar
from .common import path,seed_all,CFG
def calc(y,p):
    y=np.asarray(y); p=np.asarray(p)
    tp=int(((y=='Female')&(p=='Female')).sum()); tn=int(((y=='Male')&(p=='Male')).sum())
    fp=int(((y=='Male')&(p=='Female')).sum()); fn=int(((y=='Female')&(p=='Male')).sum()); n=len(y)
    return {'n':n,'TP':tp,'TN':tn,'FP':fp,'FN':fn,'accuracy':(tp+tn)/n if n else np.nan,
      'FPR':fp/(fp+tn) if fp+tn else np.nan,'FNR':fn/(fn+tp) if fn+tp else np.nan,'error_rate':(fp+fn)/n if n else np.nan}
def main():
    a=argparse.ArgumentParser(); a.add_argument('--predictions',default='data/processed/predictions.csv'); args=a.parse_args(); seed_all()
    df=pd.read_csv(path(args.predictions))
    for m in ['fairface','deepface']:
        if f'{m}_prediction' not in df or df[f'{m}_prediction'].isna().any(): raise SystemExit(f'{m} has missing predictions; inspect CSV errors.')
    rows=[]
    for m in ['fairface','deepface']:
        for group,g in [('OVERALL',df)]+list(df.groupby('race')):
            rows.append({'model':m,'race_group':group,**calc(g.reference_gender,g[f'{m}_prediction'])})
    met=pd.DataFrame(rows)
    # Group association: race x correct/incorrect.
    tests=[]
    for m in ['fairface','deepface']:
        ct=[]
        for race,g in df.groupby('race'):
            e=(g[f'{m}_prediction']!=g.reference_gender)
            ct.append([int(e.sum()),int((~e).sum())])
        stat,p,dof,expected=chi2_contingency(ct)
        tests.append({'model':m,'test':'chi-square race x correctness','statistic':stat,'p_value':p,'dof':dof,'min_expected':expected.min()})
    aok=df.fairface_prediction==df.reference_gender; bok=df.deepface_prediction==df.reference_gender
    tab=pd.crosstab(aok,bok).reindex(index=[True,False],columns=[True,False],fill_value=0)
    mn=mcnemar(tab,exact=True)
    paired={'test':'McNemar exact','A_correct_B_wrong':int((aok&~bok).sum()),'A_wrong_B_correct':int((~aok&bok).sum()),'p_value':float(mn.pvalue)}
    # Bootstrap confidence intervals for group-specific FPR/FNR (resample within each race group).
    rng=np.random.default_rng(CFG['seed'])
    ci_rows=[]
    B=int(CFG['bootstrap_iterations'])
    for m in ['fairface','deepface']:
        for race,g in df.groupby('race'):
            for metric in ['FPR','FNR','error_rate']:
                vals=[]
                for _ in range(B):
                    boot=g.iloc[rng.integers(0,len(g),len(g))]
                    vals.append(calc(boot.reference_gender,boot[f'{m}_prediction'])[metric])
                ci_rows.append({'model':m,'race':race,'metric':metric,
                    'estimate':calc(g.reference_gender,g[f'{m}_prediction'])[metric],
                    'ci95_low':float(np.nanquantile(vals,.025)),
                    'ci95_high':float(np.nanquantile(vals,.975))})
    # Bootstrap 95% confidence intervals for each model x race x metric.
    rng=np.random.default_rng(CFG['seed'])
    ci_rows=[]
    B=int(CFG['bootstrap_iterations'])
    for model in ['fairface','deepface']:
        for race,g in df.groupby('race'):
            for metric in ['FPR','FNR','error_rate']:
                vals=[]
                for _ in range(B):
                    boot=g.iloc[rng.integers(0,len(g),len(g))]
                    vals.append(calc(boot.reference_gender,boot[f'{model}_prediction'])[metric])
                estimate=calc(g.reference_gender,g[f'{model}_prediction'])[metric]
                ci_rows.append({'model':model,'race':race,'metric':metric,'estimate':estimate,
                    'ci95_low':float(np.nanquantile(vals,.025)),
                    'ci95_high':float(np.nanquantile(vals,.975))})
    gaps=[]
    for m in ['fairface','deepface']:
        sub=met[(met.model==m)&(met.race_group!='OVERALL')]
        for metric in ['FPR','FNR','error_rate']:
            v=sub[metric].dropna(); gaps.append({'model':m,'metric':metric,'max_minus_min':v.max()-v.min()})
    inter=[]
    for m in ['fairface','deepface']:
        for (race,gender),g in df.groupby(['race','reference_gender']):
            inter.append({'model':m,'race':race,'reference_gender':gender,'n':len(g),'error_rate':(g[f'{m}_prediction']!=g.reference_gender).mean()})
    out=path('results/tables'); out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(ci_rows).to_csv(out/'bootstrap_group_confidence_intervals.csv',index=False)
    pd.DataFrame(ci_rows).to_csv(out/'bootstrap_group_confidence_intervals.csv',index=False)
    met.to_csv(out/'main_metrics.csv',index=False); pd.DataFrame(tests).to_csv(out/'group_significance.csv',index=False)
    pd.DataFrame([paired]).to_csv(out/'paired_model_test.csv',index=False); pd.DataFrame(gaps).to_csv(out/'fairness_gaps.csv',index=False)
    pd.DataFrame(inter).to_csv(out/'intersectional_metrics.csv',index=False)
    print(met.to_string(index=False)); print('\nGroup tests:',tests,'\nPaired test:',paired,'\nGaps:',gaps)
if __name__=='__main__': main()
