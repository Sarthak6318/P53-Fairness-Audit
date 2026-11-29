import argparse,time
import pandas as pd
from tqdm import tqdm
from .common import CFG,path,seed_all,log_env
from .models import FairFaceClassifier,DeepFaceClassifier
def main():
    a=argparse.ArgumentParser(); a.add_argument('--manifest',default='data/processed/balanced_manifest.csv'); a.add_argument('--limit',type=int,default=0); a.add_argument('--output',default='data/processed/predictions.csv'); args=a.parse_args()
    seed_all(); df=pd.read_csv(path(args.manifest))
    if args.limit: df=df.head(args.limit)
    models={'fairface':FairFaceClassifier(),'deepface':DeepFaceClassifier()}
    rows=[]; start=time.time()
    for r in tqdm(df.itertuples(index=False),total=len(df)):
        x={'image_id':r.image_id,'image_path':r.image_path,'age':r.age,'race':r.race,'reference_gender':r.gender}
        for name,model in models.items():
            try:
                z=model.predict(r.image_path)
                for k,v in z.items(): x[f'{name}_{k}']=v
                x[f'{name}_error']=''
            except Exception as e:
                x[f'{name}_prediction']=None; x[f'{name}_error']=repr(e)
        rows.append(x)
    out=path(args.output); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out,index=False)
    log_env(); lp=path('results/logs/inference.txt'); lp.parent.mkdir(parents=True,exist_ok=True)
    lp.write_text(f'seed={CFG["seed"]}\nn={len(df)}\nruntime_seconds={time.time()-start:.2f}\n')
    print('Saved predictions:',out)
if __name__=='__main__': main()
