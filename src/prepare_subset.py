import argparse
import pandas as pd
from .common import CFG,path,seed_all
def main():
    a=argparse.ArgumentParser(); a.add_argument('--max-per-cell',type=int,default=CFG['max_per_cell']); a.add_argument('--full-adult',action='store_true'); args=a.parse_args()
    seed_all(); f=path('data/processed/utkface_index.csv')
    if not f.exists(): raise SystemExit('Run python -m src.audit_dataset first.')
    df=pd.read_csv(f); df=df[df.age>=CFG['adult_age_min']]
    if args.full_adult:
        out=path('data/processed/full_adult_manifest.csv')
        df.to_csv(out,index=False)
        print('Saved full eligible adult pool:',len(df),'to',out)
        print(pd.crosstab(df.race,df.gender))
        return
    counts=df.groupby(['race','gender']).size().unstack(fill_value=0)
    if set(counts.columns)!={'Male','Female'}: raise SystemExit(f'Missing gender/race cell:\n{counts}')
    n=int(counts.min().min()) if args.max_per_cell==0 else min(args.max_per_cell,int(counts.min().min()))
    if n<1: raise SystemExit(f'No common cell size:\n{counts}')
    parts=[g.sample(n=n,random_state=CFG['seed']) for _,g in df.groupby(['race','gender'],sort=True)]
    sub=pd.concat(parts).sample(frac=1,random_state=CFG['seed']).reset_index(drop=True)
    sub['subset_seed']=CFG['seed']
    out=path('data/processed/balanced_manifest.csv'); sub.to_csv(out,index=False)
    print('Eligible counts:\n',counts,'\nSelected per race x gender cell:',n)
    print('Balanced counts:\n',pd.crosstab(sub.race,sub.gender),'\nTotal:',len(sub),'\nSaved:',out)
if __name__=='__main__': main()
