import pandas as pd, numpy as np, re
bx=pd.read_pickle('boxes.pkl')
sp=pd.read_csv('/home/user/repo/splits/split_v1.csv')
sp['ver']=np.where(sp.image.str.contains('_jpeg_jpg.rf.'),'B',np.where(sp.image.str.contains('_jpeg.rf.'),'A','-'))
v=sp[sp.ver!='-'].groupby('group').ver.agg(set)
both=v[v.apply(lambda s:s=={'A','B'})].index
print('photos with both annotation versions',len(both))
s=sp[sp.group.isin(both)]
agg=s.groupby(['group','ver'])[['n_egg','n_frass','n_damage','n_larva','n_healthy','n_streak']].mean().unstack()
d=pd.DataFrame({k:(agg[(k,'B')]-agg[(k,'A')]) for k in ['n_egg','n_frass','n_damage','n_larva','n_healthy','n_streak']})
print('groups where egg count differs',(d.n_egg!=0).sum(),' frass differs',(d.n_frass!=0).sum(),' damage differs',(d.n_damage!=0).sum(),' any differs',(d.abs().sum(1)>0).sum())
print(pd.concat([agg.n_egg,agg.n_frass,agg.n_damage],axis=1)[d.n_egg!=0])
print('version totals'); print(s.groupby('ver')[['n_egg','n_frass','n_damage','n_larva']].sum())
# spatial: egg boxes in B vs frass boxes in A (first copy each), try flips
def box(r): return np.array([r.cx-r.w/2,r.cy-r.h/2,r.cx+r.w/2,r.cy+r.h/2])
def iou(a,b):
  iw=max(0,min(a[2],b[2])-max(a[0],b[0]));ih=max(0,min(a[3],b[3])-max(a[1],b[1]));i=iw*ih
  return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def flip(b,f):
  x1,y1,x2,y2=b
  if 'h' in f: x1,x2=1-x2,1-x1
  if 'v' in f: y1,y2=1-y2,1-y1
  return np.array([x1,y1,x2,y2])
res=[]
for gname in d[d.n_egg!=0].index:
  ims=s[s.group==gname]
  for ia in ims[ims.ver=='A'].image:
   for ib in ims[ims.ver=='B'].image:
    A=bx[bx.image==ia]; B=bx[bx.image==ib]
    best=None
    for f in ['','h','v','hv']:
      # align on all boxes regardless of class
      sc=np.mean([max([iou(flip(box(b),f),box(a)) for _,a in A.iterrows()],default=0) for _,b in B.iterrows()])
      if best is None or sc>best[0]: best=(sc,f)
    f=best[1]
    for _,e in B[B.c=='egg'].iterrows():
      cand=[(iou(flip(box(e),f),box(a)),a.c) for _,a in A.iterrows()]
      m=max(cand,default=(0,'none'))
      # also containment of A boxes inside egg region
      res.append(dict(group=gname,A=ia,B=ib,flip=f,align=round(best[0],2),best_iou=round(m[0],2),best_cls=m[1] if m[0]>0.1 else 'none'))
r=pd.DataFrame(res).drop_duplicates(['group','B','best_iou','best_cls']); r.to_csv('dual_version_eggs.csv',index=False)
print(r.groupby('group').agg(align=('align','max'),flip=('flip','first')))
r1=r.sort_values('align',ascending=False).drop_duplicates(['group','B']).groupby('group').head(100)
print(pd.DataFrame(res).sort_values('align',ascending=False).groupby(['group']).apply(lambda t:t[t.A==t.A.iloc[0]][t.B==t.B.iloc[0]].best_cls.value_counts().to_dict()))
