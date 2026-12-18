from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from src.evaluate import run
import numpy as np

def save(name):
 plt.tight_layout()
 plt.savefig('reports/'+name+'.png',dpi=160,bbox_inches='tight')
 plt.close()
colors=['#166658','#576995','#09858b','#cb6523','#6a497e','#857442']
fig,ax=plt.subplots(figsize=(8,3.5))
for n,color in zip(['ppo','dqn'],colors):
 d=pd.read_json('reports/'+n+'.json')
 ax.plot(d.episode,d.reward.rolling(15).mean(),label=n.upper(),color=color)
ax.set(xlabel='Episode',ylabel='Return · 15-episode mean')
ax.legend(frameon=False)
save('learning')
df=pd.read_csv('reports/results.csv')
g=df[df.scenario=='normal'].groupby('model')[['kg','wait','completed']].mean()
fig,ax=plt.subplots(figsize=(8,4))
for (i,(name,r)),color in zip(enumerate(g.iterrows()),colors):
 ax.scatter(r.wait,r.kg,s=75,c=color)
 ax.annotate(name if name!='traffic' else 'Traffic-only PPO',(r.wait,r.kg),xytext=(8,5),textcoords='offset points')
ax.set(xlim=(0.45,3.75),ylim=(43,53),xlabel='Mean current stop duration (s)',ylabel='CO₂ (kg per run)')
save('tradeoff')
fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout='constrained')
for ax,u in zip(axes,[0,2]):
 out=list(run(seed=92001,u=u))[0]
 im=ax.imshow(out['grid'],origin='lower',extent=[0,360,0,360],vmin=0,vmax=65,cmap='inferno')
 ax.set(title=f'Eastward wind {u} m/s',xlabel='East (m)',ylabel='North (m)')
fig.colorbar(im,ax=axes,label='Excess CO₂ (mg/m³)')
fig.savefig('reports/wind.png',dpi=160)
