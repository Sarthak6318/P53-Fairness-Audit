import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from .common import path
def main():
    t=path('results/tables/main_metrics.csv'); out=path('results/figures'); out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(t); d=d[d.race_group!='OVERALL']
    for metric in ['FPR','FNR','error_rate']:
        plt.figure(figsize=(8,4.5)); sns.barplot(data=d,x='race_group',y=metric,hue='model')
        plt.ylabel(metric); plt.xlabel('UTKFace race group'); plt.tight_layout(); plt.savefig(out/f'{metric.lower()}_by_group.png',dpi=200); plt.close()
    for m in ['fairface','deepface']:
        r=pd.read_csv(t); r=r[(r.model==m)&(r.race_group=='OVERALL')].iloc[0]
        cm=[[r.TP,r.FN],[r.FP,r.TN]]
        plt.figure(figsize=(4.8,4)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Pred Female','Pred Male'],yticklabels=['Actual Female','Actual Male'])
        plt.title(m+' confusion matrix'); plt.tight_layout(); plt.savefig(out/f'confusion_matrix_{m}.png',dpi=200); plt.close()
    g=pd.read_csv(path('results/tables/fairness_gaps.csv'))
    plt.figure(figsize=(7,4)); sns.barplot(data=g,x='metric',y='max_minus_min',hue='model'); plt.ylabel('Max - min rate'); plt.tight_layout(); plt.savefig(out/'fairness_gaps.png',dpi=200); plt.close()
    i=pd.read_csv(path('results/tables/intersectional_metrics.csv'))
    for m in i.model.unique():
        q=i[i.model==m].pivot(index='race',columns='reference_gender',values='error_rate')
        plt.figure(figsize=(6,4)); sns.heatmap(q,annot=True,fmt='.1%',cmap='YlOrRd'); plt.title(m+' intersectional errors')
        plt.tight_layout(); plt.savefig(out/f'intersectional_{m}.png',dpi=200); plt.close()
    print('Figures saved:',out)
if __name__=='__main__': main()
