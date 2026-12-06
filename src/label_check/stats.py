import sys; sys.path.insert(0,'/home/user/repo')
import pandas as pd, numpy as np
from src.ndjson_io import load_tables
F='/mnt/user-data/uploads/maize-trio-karaagro/data/kara-agro-ai-maize.ndjson'
im,bx=load_tables(F)
sp=pd.read_csv('/home/user/repo/splits/split_v1.csv')
bx=bx.merge(sp[['image','split','group']],on='image').merge(im[['image','width','height']],on='image')
m={'fall armyworm egg':'egg','fall armyworm frass':'frass','fall armyworm larva':'larva','fall armyworm larval damage':'damage'}
bx=bx[bx.cls_name.isin(m)].copy(); bx['c']=bx.cls_name.map(m)
bx['area']=bx.w*bx.h*100; bx['side']=np.sqrt(bx.w*bx.h)
bx['px1280']=np.sqrt(bx.w*bx.width*bx.h*bx.height)*1280/np.maximum(bx.width,bx.height)
bx['aspect']=np.maximum(bx.w*bx.width,bx.h*bx.height)/np.minimum(bx.w*bx.width,bx.h*bx.height)
g=bx.groupby('c')
print(g.area.describe(percentiles=[.1,.25,.5,.75,.9]).round(2))
print(g.px1280.describe(percentiles=[.1,.5,.9]).round(0))
print(g.aspect.median().round(2))
print(bx.groupby(['c','split']).size().unstack())
bpi=bx.groupby(['c','image']).size().groupby('c').agg(['median','mean','max']); print(bpi)
bx.to_pickle('boxes.pkl')
# overlap egg vs frass same image
def iou(a,b):
  ax1,ay1,ax2,ay2=a.cx-a.w/2,a.cy-a.h/2,a.cx+a.w/2,a.cy+a.h/2
  bx1,by1,bx2,by2=b.cx-b.w/2,b.cy-b.h/2,b.cx+b.w/2,b.cy+b.h/2
  iw=max(0,min(ax2,bx2)-max(ax1,bx1)); ih=max(0,min(ay2,by2)-max(ay1,by1)); i=iw*ih
  return i/(a.w*a.h+b.w*b.h-i), i/(a.w*a.h), i/(b.w*b.h)
eggimgs=bx[bx.c=='egg'].image.unique()
rows=[]
for img in eggimgs:
  s=bx[bx.image==img]; E=s[s.c=='egg']; Fr=s[s.c=='frass']; D=s[s.c=='damage']
  for _,e in E.iterrows():
    best=max([iou(e,f) for _,f in Fr.iterrows()],default=(0,0,0),key=lambda t:t[0])
    cont=max([iou(e,f)[1] for _,f in Fr.iterrows()],default=0)
    contD=max([iou(e,f)[1] for _,f in D.iterrows()],default=0)
    rows.append(dict(image=img,split=e.split,iou_frass=best[0],egg_in_frass=cont,egg_in_damage=contD,n_frass_img=len(Fr)))
o=pd.DataFrame(rows); o.to_csv('egg_overlap.csv',index=False)
print('egg boxes',len(o),'imgs with frass too',(bx[bx.c=='frass'].image.isin(eggimgs)).sum(), 'egg imgs having frass', o.groupby('image').n_frass_img.first().gt(0).mean())
for t in [0.3,0.5]: print('egg boxes with frass IoU>=',t,(o.iou_frass>=t).mean().round(3))
print('egg box >=50% inside a frass box',(o.egg_in_frass>=.5).mean().round(3),'inside damage',(o.egg_in_damage>=.5).mean().round(3))
