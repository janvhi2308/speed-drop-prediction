"""Figures and a summary table from results/*.json."""
from lib import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('results/figures',exist_ok=True)
R=json.load(open('results/summary.json')); N=json.load(open('results/stress_nn.json')); S=R['seeds']
nm=['severe','heavy','moderate','free flow']; g=np.array([N[f'gate|caf|{s}']['reg'] for s in(42,1,2,3,4)]); ab=np.array([N[f'ablate|caf|{s}'] for s in(42,1,2,3,4)])
fig,ax=plt.subplots(1,2,figsize=(6.6,2.5)); C=['#4477AA','#CC6677','#999933']; L=['weather','traffic','road']; x=np.arange(4)
for k in range(3):
    ax[0].bar(x+(k-1)*.26,g[:,:,k].mean(0),.25,yerr=[g[:,:,k].mean(0)-g[:,:,k].min(0),g[:,:,k].max(0)-g[:,:,k].mean(0)],color=C[k],capsize=2,label=L[k])
    dd=(ab[:,:,0]-ab[:,:,k+1])/ab[:,:,0]*100; ax[1].bar(x+(k-1)*.26,dd.mean(0),.25,yerr=[dd.mean(0)-dd.min(0),dd.max(0)-dd.mean(0)],color=C[k],capsize=2)
ax[0].set_ylabel('Mean gate weight'); ax[1].set_ylabel('PR-AUC lost if removed (%)'); ax[1].axhline(0,color='k',lw=.6)
for q,a in enumerate(ax): a.set_xticks(x,nm,fontsize=8); a.spines[['top','right']].set_visible(False); a.set_title('ab'[q],loc='left',fontweight='bold',fontsize=10); a.tick_params(labelsize=8)
ax[0].legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig('results/figures/gate.png',dpi=130)
vv=[('all six, observed','lgb_all_concat'),('all six, random day','lgb_placebo'),('all six, shuffled','lgb_iid')]+[('+ '+a,'lgb_plus_'+b) for a,b in(('temperature','temp'),('humidity','rh'),('precipitation','precip'),('pressure','pressure'),('wind','wind'),('cloud','cloud'))]
base=S['lgb_traffic_road']['pr'][0]; fig,a=plt.subplots(figsize=(4.0,2.7)); z=[S[g]['pr'][0]-base for _,g in vv]
a.barh([l for l,_ in vv][::-1],z[::-1],color=['#88CCEE']*6+['#999933','#DDCC77','#CC6677']); a.axvline(0,color='k',lw=.6); a.set_xlabel('Change in test PR-AUC',fontsize=8); a.tick_params(labelsize=8); a.spines[['top','right']].set_visible(False)
for i,q in enumerate(z[::-1]): a.text(q+(.0004 if q>=0 else -.0004),i,f'{q:+.3f}',va='center',ha='left' if q>=0 else 'right',fontsize=7)
a.set_xlim(min(z)-.009,max(max(z),0)+.008); fig.tight_layout(); fig.savefig('results/figures/weather.png',dpi=130)
with open('results/summary.csv','w') as f:
    f.write('model,seeds,pr_auc_mean,pr_auc_sd,roc_auc_mean,brier_mean\n')
    for k,v in sorted(S.items()): f.write(f"{k},{v['pr'][2]},{v['pr'][0]:.4f},{v['pr'][1]:.4f},{v['roc'][0]:.4f},{v['brier'][0]:.4f}\n")
