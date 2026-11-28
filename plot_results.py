import argparse
from pathlib import Path
import struct
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('csv')
p.add_argument('--out', default='../plots')
p.add_argument('--grid-dir', default=str(Path(__file__).resolve().parent))
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(a.csv)
keys = ['implementation','size','iterations','ranks','threads','workers']
configs = {'serial':[(1,1)], 'pth':[(1,t) for t in (1,2,4,8)], 'omp':[(1,t) for t in (1,2,4,8)], 'mpi':[(r,1) for r in (1,2,4,8)], 'hybrid':[(1,1),(1,2),(2,1),(1,4),(2,2),(4,1),(1,8),(2,4),(4,2),(8,1)]}
expected = {(i,n,1000,r,t,r*t,j) for i,cs in configs.items() for r,t in cs for n in (512,1024,2048) for j in (1,2,3)}
actual = set(d[keys+['trial']].itertuples(index=False,name=None))
if len(d)!=207 or actual!=expected:
    raise ValueError('Missing, duplicate or unexpected benchmark trials')
if not d.correct.astype(str).str.lower().eq('true').all():
    raise ValueError('Failed correctness check')
metrics = ['T_total','T_computation','T_other','max_abs_difference']
if not np.isfinite(d[metrics].to_numpy()).all() or (d[metrics]<0).any().any() or (d.T_total<=0).any() or (d.max_abs_difference>1e-9).any():
    raise ValueError('Invalid benchmark measurements')
g = d.groupby(keys,as_index=False).agg(runtime=('T_total','mean'),runtime_std=('T_total','std'),computation=('T_computation','mean'),overhead=('T_other','mean'),max_error=('max_abs_difference','max'),trials=('trial','count'))
names = dict(serial='Serial',pth='Pthreads',omp='OpenMP',mpi='MPI',hybrid='Hybrid')
g['label'] = g.apply(lambda r: f'Hybrid {r.ranks}x{r.threads}' if r.implementation=='hybrid' else f'{names[r.implementation]} {r.workers}',axis=1)
base = g[g.implementation=='serial'].set_index('size').runtime
g['serial_runtime']=g['size'].map(base)
g['speedup']=g.serial_runtime/g.runtime
g['efficiency']=100*g.speedup/g.workers
g['overhead_percent']=100*g.overhead/g.runtime
g.to_csv(out/'benchmark_summary.csv',index=False)
def save(fig,name):
    fig.tight_layout(); fig.savefig(out/name,dpi=200); plt.close(fig)
def selected(s,i):
    s=s[s.implementation==i]
    if i=='hybrid':
        s=s[s.apply(lambda r:(r.ranks,r.threads) in [(1,1),(1,2),(2,2),(2,4)],axis=1)]
    return s.sort_values('workers')
for n,s in g.groupby('size'):
    for metric,label in [('runtime','Runtime (seconds)'),('speedup','Speedup (x)'),('efficiency','Efficiency (%)')]:
        fig,ax=plt.subplots(figsize=(9,6))
        for i in ('pth','omp','mpi','hybrid'):
            z=selected(s,i); name=names[i]+(' (selected configs)' if i=='hybrid' else '')
            if metric=='runtime': ax.errorbar(z.workers,z.runtime,yerr=z.runtime_std,marker='o',capsize=4,label=name)
            else: ax.plot(z.workers,z[metric],marker='o',label=name)
        if metric=='runtime': ax.axhline(base[n],ls='--',color='gray',label='Serial baseline')
        elif metric=='speedup': ax.plot([1,2,4,8],[1,2,4,8],'--',color='gray',label='Ideal')
        else: ax.axhline(100,ls='--',color='gray',label='Ideal')
        ax.set(xticks=[1,2,4,8],xlabel='Total workers',ylabel=label,title=f'{metric.title()}: {n}x{n}'); ax.grid(alpha=.25); ax.legend(); save(fig,f'{metric}_{n}.png')
    s=s.sort_values(['implementation','workers','ranks']); x=np.arange(len(s))
    fig,ax=plt.subplots(figsize=(14,6)); ax.bar(x,s.computation,label='Computation'); ax.bar(x,s.overhead,bottom=s.computation,label='Other'); ax.set_xticks(x,s.label,rotation=55,ha='right'); ax.set(ylabel='Seconds',title=f'Time breakdown: {n}x{n}'); ax.legend(); save(fig,f'overhead_{n}.png')
    fig,ax=plt.subplots(figsize=(14,6)); ax.bar(x,s.runtime_std); ax.set_xticks(x,s.label,rotation=55,ha='right'); ax.set(ylabel='Sample standard deviation (seconds)',title=f'Runtime variability: {n}x{n}'); save(fig,f'variability_{n}.png')
    h=s[s.implementation=='hybrid']; fig,ax=plt.subplots(figsize=(11,6)); ax.bar(h.label,h.runtime,yerr=h.runtime_std,capsize=4); ax.tick_params(axis='x',rotation=45); ax.set(ylabel='Seconds',xlabel='MPI ranks x OpenMP threads',title=f'Hybrid configurations: {n}x{n}'); save(fig,f'hybrid_comparison_{n}.png')
fig,ax=plt.subplots(figsize=(9,6))
for i in names:
    s=selected(g,i); s=s[s.workers==(1 if i=='serial' else 8)].sort_values('size'); ax.errorbar(s['size'],s.runtime,yerr=s.runtime_std,marker='o',capsize=4,label=names[i]+(' (2x4)' if i=='hybrid' else ''))
ax.set(xticks=[512,1024,2048],xlabel='Grid width/height',ylabel='Seconds',title='Runtime versus grid size'); ax.legend(); save(fig,'runtime_vs_size.png')
for n in (512,1024,2048):
    file=Path(a.grid_dir)/f'serial_{n}.dat'
    if not file.exists():
        print('Skipping heatmap: missing',file); continue
    with file.open('rb') as f:
        nr,nc=struct.unpack('ii',f.read(8)); grid=np.fromfile(f,dtype=np.float64,count=nr*nc).reshape(nr,nc)
    fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(grid,cmap='coolwarm',vmin=0,vmax=1); fig.colorbar(im,ax=ax,label='Temperature'); ax.set(title=f'Final serial thermal distribution: {nr}x{nc}',xlabel='Column',ylabel='Row'); save(fig,f'heatmap_serial_{n}.png')
print('Verified trials:',len(d),'Maximum error:',d.max_abs_difference.max())
print('Saved plots and summary in',out)