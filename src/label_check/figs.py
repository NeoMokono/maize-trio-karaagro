import pandas as pd, numpy as np, os, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
D='/mnt/user-data/uploads/data/'; O='/home/user/work/out/'; os.makedirs(O,exist_ok=True)
bx=pd.read_pickle('boxes.pkl'); have=set(os.listdir(D))
COL={'egg':(255,0,200),'frass':(255,150,0),'larva':(0,220,0),'damage':(160,160,160)}
def draw(img,boxes,w=4):
  im=Image.open(D+img).convert('RGB'); W,H=im.size; d=ImageDraw.Draw(im)
  for _,b in boxes.iterrows():
    x1,y1,x2,y2=(b.cx-b.w/2)*W,(b.cy-b.h/2)*H,(b.cx+b.w/2)*W,(b.cy+b.h/2)*H
    d.rectangle([x1,y1,x2,y2],outline=COL[b.c],width=w if b.c in('egg','frass') else 2)
  return im
# Fig1 dual annotation
sp=pd.read_csv('/home/user/repo/splits/split_v1.csv')
G=['37556F43-56A1-4717-86E0-A20E1EF14A8F','50574897-A59B-47F0-9A50-ABF8C44B2F15','4757198C-DBE3-4A00-8033-81E3102AC85B','05490144-093C-4FE1-9396-958322B51BB8']
fig,ax=plt.subplots(2,len(G),figsize=(4*len(G),11))
for j,g in enumerate(G):
  s=sp[sp.group==g]; A=s[s.image.str.contains('_jpeg.rf.')].image.iloc[0]; B=s[s.image.str.contains('_jpeg_jpg.rf.')].image.iloc[0]
  for i,(img,lab) in enumerate([(A,'Version 1'),(B,'Version 2')]):
    t=bx[bx.image==img]; ax[i,j].imshow(draw(img,t,6)); ax[i,j].axis('off')
    n=t.c.value_counts()
    ax[i,j].set_title(f"{lab}: egg {n.get('egg',0)}, frass {n.get('frass',0)}, damage {n.get('damage',0)}\n{g[:8]} ({s.split.iloc[0]})",fontsize=10)
fig.suptitle('Same photo, two annotation versions in the dataset (magenta = egg, orange = frass, grey = damage)',fontsize=13)
plt.tight_layout(rect=(0,0,1,0.96),h_pad=3); plt.savefig(O+'fig_dual_annotation.png',dpi=110); plt.close()
# crop sheets
def crops(sel,n,fname,title,seed=0):
  sel=sel[sel.image.isin(have)].sample(min(n,len(sel[sel.image.isin(have)])),random_state=seed)
  sel=sel.sort_values('area')
  cols=8; rows=int(np.ceil(len(sel)/cols)); T=160
  sheet=Image.new('RGB',(cols*T,rows*(T+18)),'white'); d=ImageDraw.Draw(sheet)
  for k,(_,b) in enumerate(sel.iterrows()):
    im=Image.open(D+b.image).convert('RGB'); W,H=im.size
    x1,y1,x2,y2=(b.cx-b.w/2)*W,(b.cy-b.h/2)*H,(b.cx+b.w/2)*W,(b.cy+b.h/2)*H
    pw,ph=(x2-x1)*.15+5,(y2-y1)*.15+5
    c=im.crop((max(0,x1-pw),max(0,y1-ph),min(W,x2+pw),min(H,y2+ph)))
    dd=ImageDraw.Draw(c); dd.rectangle([x1-max(0,x1-pw),y1-max(0,y1-ph),x2-max(0,x1-pw),y2-max(0,y1-ph)],outline=COL[b.c],width=2)
    c.thumbnail((T,T)); r,q=divmod(k,cols)
    sheet.paste(c,(q*T+(T-c.width)//2,r*(T+18)+(T-c.height)//2))
    d.text((q*T+4,r*(T+18)+T+2),f"{b.area:.1f}% {b.split}",fill='black')
  sheet.save(O+fname); print(fname,len(sel))
val=bx[bx.split=='val']
crops(val[val.c=='egg'],48,'crops_egg_val.png','egg')
eggimgs=set(bx[bx.c=='egg'].image)
crops(val[(val.c=='frass')&(val.image.isin(eggimgs))],24,'crops_frass_in_egg_images.png','frass')
crops(val[(val.c=='frass')&(~val.image.isin(eggimgs))],24,'crops_frass_other.png','frass')
crops(val[val.c=='larva'],16,'crops_larva_val.png','larva')
# size figure
fig,ax=plt.subplots(1,2,figsize=(11,4))
order=['egg','larva','frass','damage']
data=[np.log10(bx[bx.c==c].area.clip(lower=1e-3)) for c in order]
ax[0].boxplot(data,tick_labels=order,showfliers=False); ax[0].set_yticks([-1,0,1,2]); ax[0].set_yticklabels(['0.1%','1%','10%','100%']); ax[0].set_ylabel('box area (% of image)'); ax[0].set_title('Box size by class (all splits)')
bpi=bx.groupby(['c','image']).size().reset_index(name='n')
ax[1].boxplot([bpi[bpi.c==c].n for c in order],tick_labels=order,showfliers=False); ax[1].set_ylabel('boxes per image (images with the class)'); ax[1].set_title('Boxes per image')
plt.tight_layout(); plt.savefig(O+'fig_box_size.png',dpi=130)
