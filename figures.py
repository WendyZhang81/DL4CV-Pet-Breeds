"""Rebuild the learning curves and breed confusion panels without retraining."""
from pathlib import Path
import json, csv
import matplotlib.pyplot as plt
import numpy as np

root = Path('results')
out = Path('report')
out.mkdir(exist_ok=True)
names = ['resnet_head','resnet_full','vit_head','vit_full','vit_jitter']
titles = ['ResNet head','ResNet full','ViT head','ViT full','ViT + jitter']
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'text.color':'#183347'})
fig, axs = plt.subplots(2,5,figsize=(11.6,4.3),sharex=True,sharey='row')
for j,run in enumerate(names):
    history = json.loads((root/run/'history.json').read_text())
    best = max(history,key=lambda h:h['val']['acc'])['epoch']
    axs[0,j].set_title(titles[j],weight='bold',fontsize=10)
    for i,key in enumerate(['acc','loss']):
        ax=axs[i,j]
        ax.grid(axis='y',color='#dee3e7',linewidth=.7)
        ax.spines[['top','right']].set_visible(False)
        for part,color in [('train','#166b76'),('val','#be511d')]:
            values=[h[part][key]*(100 if i==0 else 1) for h in history]
            ax.plot(range(1,len(history)+1),values,'o-',color=color,ms=3,lw=1.6,label=part)
        ax.scatter(best,values[best-1],s=55,facecolor='white',edgecolor='#be511d',lw=1.7,zorder=4)
        ax.set_xticks([1,2,4,6,8])
        ax.set_xlim(.6,8.4)
        if not j:ax.set_ylabel(['Accuracy (%)','Cross-entropy'][i])
axs[0,0].set_ylim(60,103)
axs[1,0].set_ylim(-.04,1.6)
fig.tight_layout(rect=[0,.05,1,1],pad=.6)
fig.text(.5,.015,'Epoch',ha='center')
fig.savefig(out/'learning.pdf',bbox_inches='tight')
plt.close()
labels=['Birman','Ragdoll','Siamese','Bengal','Egyptian Mau','American Pit Bull Terrier','Staffordshire Bull Terrier']
short=labels[:5]+['Pit bull','Staffordshire']
fig,axs=plt.subplots(1,2,figsize=(11,4.6))
for ax,run,title in zip(axs,names[3:],['ViT full','ViT full with color jitter']):
    with (root/(run+'_matrix.csv')).open() as f:
        rows={v['truth']:v for v in csv.DictReader(f)}
    mat=np.array([[int(rows[i][j]) for j in labels] for i in labels])
    counts=[sum(int(v) for k,v in rows[i].items() if k!='truth') for i in labels]
    mat=np.c_[mat,counts-mat.sum(1)]
    ax.imshow(mat,cmap='Blues',vmin=0,vmax=100)
    ax.set_xticks(range(8),short+['Other'],rotation=45,ha='right',fontsize=10)
    ax.set_yticks(range(7),short,fontsize=10)
    ax.set_title(title,fontsize=13,weight='bold')
    for (i,j),v in np.ndenumerate(mat):
        ax.text(j,i,str(v) if v else '·',ha='center',va='center',fontsize=11,color='white' if v>57 else '#152f40')
fig.tight_layout()
fig.savefig(out/'breeds_matrix.pdf',bbox_inches='tight')
