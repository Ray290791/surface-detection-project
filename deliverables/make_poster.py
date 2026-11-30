import textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

# ---- EDIT THESE and re-run to regenerate ----
TEAM = "[Student Name 1] · [Student Name 2] · [Student Name 3] · [Student Name 4]"
GUIDE = "Under the guidance of [Guide Name, Designation]"
DEPT = "[Department / School] · [University], [City] · 2026–27"
# ---------------------------------------------
NAVY="#1B2A4A"; GOLD="#B8860B"; LIGHT="#EEF1F7"; BLUE="#3B5B92"; GREEN="#2E7D5B"; RED="#B5473A"
W,H=16.54,23.39
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis("off")
F="DejaVu Sans"
def T(x,y,s,size=20,color="#222",weight="normal",ha="left",va="top",style="normal",**k):
    return ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va=va,fontstyle=style,family=F,**k)
def para(x,y,s,width,size=20,color="#222",lh=0.42,bullet=False):
    cy=y
    for item in s:
        lines=textwrap.wrap(item,width)
        for i,l in enumerate(lines):
            T(x+(0.35 if bullet else 0),cy,l,size,color)
            if bullet and i==0: T(x,cy,"▪",size,GOLD)
            cy+=lh
        cy+=0.12
    return cy
def panel(x,y,w,h,title):
    ax.add_patch(Rectangle((x,y),w,h,fc="white",ec="#C9D0DE",lw=2))
    ax.add_patch(Rectangle((x,y),w,0.8,fc=NAVY,ec="none"))
    ax.add_patch(Rectangle((x,y),0.14,0.8,fc=GOLD,ec="none"))
    T(x+0.4,y+0.4,title,26,"white","bold",va="center")
    return y+1.05
def box(x,y,w,h,s,fc=LIGHT,ec=BLUE,size=17,color="#111"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec=ec,lw=2))
    T(x+w/2,y+h/2,s,size,color,ha="center",va="center",weight="bold")
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=28,lw=3,color=NAVY))

# header
ax.add_patch(Rectangle((0,0),W,3.7,fc=NAVY,ec="none")); ax.add_patch(Rectangle((0,3.7),W,0.12,fc=GOLD,ec="none"))
T(W/2,0.55,"Automated Surface Defect Detection on Ceramic Tiles",38,"white","bold","center")
T(W/2,1.55,"YOLOv8 · Synthetic Data Generation · Tiled 4K Inference",32,"#E8C872","normal","center")
T(W/2,2.35,TEAM,26,"white","bold","center")
T(W/2,2.85,GUIDE,22,"white","normal","center",style="italic")
T(W/2,3.790-0.02,"",1)
T(W/2,3.22,DEPT,20,"#CBD3E6","normal","center")

LM=0.6; CW=7.45; X2=LM+CW+0.44
# Row A
y0=4.15
yi=panel(LM,y0,CW,4.7,"1  Problem & Objectives")
para(LM+0.35,yi+0.1,[
 "Manual tile inspection is slow, subjective and misses hairline flaws.",
 "Goal: detect and localise scratches, chips and cracks from ordinary phone photos (1864×4096 px).",
 "Challenge: labelled defect data is scarce and defects are tiny relative to the image.",
 "Target: accurate, repeatable inspection on a single consumer GPU."],47,18,bullet=True,lh=0.36)
yi=panel(X2,y0,CW,4.7,"2  System Pipeline")
bw,bh=2.0,0.95
xs=[X2+0.3,X2+2.75,X2+5.2]
box(xs[0],yi+0.2,bw,bh,"4K Phone\nPhoto"); box(xs[1],yi+0.2,bw,bh,"1024px\nSliding Tiles"); box(xs[2],yi+0.2,bw,bh,"YOLOv8m\nDetector",fc="#F6E7BE",ec=GOLD)
arrow(xs[0]+bw,yi+0.675,xs[1],yi+0.675); arrow(xs[1]+bw,yi+0.675,xs[2],yi+0.675)
box(xs[2],yi+1.85,bw,bh,"Per-class\nConfidence"); box(xs[1],yi+1.85,bw,bh,"Containment\nNMS Merge"); box(xs[0],yi+1.85,bw,bh,"Annotated\nOutput",fc="#D5EBDD",ec=GREEN)
arrow(xs[2]+bw/2,yi+1.15,xs[2]+bw/2,yi+1.85); arrow(xs[2],yi+2.325,xs[1]+bw,yi+2.325); arrow(xs[1],yi+2.325,xs[0]+bw,yi+2.325)
T(X2+CW/2,yi+3.1,"Detects: Scratch · Chip · Crack (with confidence)",18,GOLD,"bold","center")

# Row B
y1=9.1
yi=panel(LM,y1,CW,5.9,"3  Synthetic Dataset Engine")
y=para(LM+0.35,yi+0.1,[
 "Real labels are expensive, so training images are generated procedurally.",
 "Real defect crops are composited onto clean tile backgrounds; chips are placed only at edges and corners.",
 "Reinhard LAB colour transfer matches defect tone to each tile.",
 "Unlabelled distractors (pinholes, dust, water rings) teach the model to ignore glaze texture."],47,17,bullet=True,lh=0.355)
for i,(n,l) in enumerate([("423","real defect crops"),("45","clean backgrounds"),("1,800","train images"),("200","val images")]):
    bx=LM+0.3+i*1.78
    ax.add_patch(FancyBboxPatch((bx,y1+4.65),1.6,1.0,boxstyle="round,pad=0.02,rounding_size=0.1",fc=LIGHT,ec=BLUE,lw=1.5))
    T(bx+0.8,y1+4.95,n,24,NAVY,"bold","center"); T(bx+0.8,y1+5.4,l,11.5,"#333","normal","center")
yi=panel(X2,y1,CW,5.9,"4  Tiled Inference for 4K Photos")
# tile diagram
tx,ty,tw,th=X2+0.4,yi+0.1,2.1,3.9
ax.add_patch(Rectangle((tx,ty),tw,th,fc="#E4E0D6",ec="#444",lw=2))
import numpy as np
for k,(c,y_) in enumerate([("#2E7D5B",ty),("#3B5B92",ty+1.1),("#B8860B",ty+2.2)]):
    ax.add_patch(Rectangle((tx,y_),tw,tw if y_+tw<=ty+th else ty+th-y_,fc="none",ec=c,lw=3,ls="--"))
for (dx,dy,c) in [(0.4,0.7,RED),(1.4,1.6,RED),(0.7,3.3,RED)]:
    ax.add_patch(Rectangle((tx+dx,ty+dy),0.45,0.18,fc="none",ec=RED,lw=2.5))
T(tx+tw/2,ty+th+0.1,"1864×4096 px tile photo",13,"#333",ha="center")
para(X2+2.9,yi+0.0,[
 "Full-frame inference downsamples away hairline scratches and micro-chips.",
 "Instead, 1024×1024 windows slide across the photo with 250 px overlap.",
 "Per-class containment NMS removes duplicates at seams so each defect is counted once."],28,17,bullet=True,lh=0.37)

# Row C results
y2=15.25
yi=panel(LM,y2,W-2*LM,5.0,"5  Results on Unseen Real-World 4K Photos (16 held-out, hand-labelled)")
fa=fig.add_axes([ (LM+0.3)/W, 1-(y2+5.0-0.15)/H, 8.4/W, 3.6/H ])
cls=["Scratch","Chip","Crack","Overall"]; P=[92.9,85.7,55.6,84.8]; R=[76.5,87.8,55.6,79.8]; F1=[83.9,86.7,55.6,82.2]
xx=np.arange(4); bw_=0.26
for off,v,c,l in [(-bw_,P,BLUE,"Precision"),(0,R,GOLD,"Recall"),(bw_,F1,GREEN,"F1 ×100")]:
    b=fa.bar(xx+off,v,bw_,color=c,label=l)
    for r_,vv in zip(b,v): fa.text(r_.get_x()+r_.get_width()/2,vv+1.2,f"{vv:.1f}",ha="center",fontsize=12.5,fontweight="bold")
fa.set_xticks(xx); fa.set_xticklabels(cls,fontsize=17); fa.set_ylim(0,110); fa.set_ylabel("%",fontsize=16)
fa.tick_params(axis="y",labelsize=14); fa.legend(fontsize=14,ncol=3,loc="upper center",frameon=False)
for s in ["top","right"]: fa.spines[s].set_visible(False)
# big stats
sx=LM+9.0
for i,(n,l,c) in enumerate([("0.822","Overall F1",GREEN),("84.8%","Precision",BLUE),("79.8%","Recall",GOLD)]):
    bx=sx+i*2.2
    ax.add_patch(FancyBboxPatch((bx,yi+0.15),2.0,1.45,boxstyle="round,pad=0.02,rounding_size=0.12",fc=LIGHT,ec=c,lw=2.5))
    T(bx+1.02,yi+0.5,n,34,c,"bold","center"); T(bx+1.02,yi+1.2,l,16,"#333","normal","center")
para(sx,yi+1.95,[
 "Per-class confidence calibration (scratch ≥0.35, chip ≥0.60, crack ≥0.50) lifted overall F1 from 0.798 to 0.822 with zero retraining.",
 "Chips and scratches are detected reliably; cracks are the weakest class (F1 0.556) and the main target for future work."],
 47,16.5,bullet=True,lh=0.36)

# Row D
y3=20.55
yi=panel(LM,y3,CW,2.35,"6  Training Configuration")
T(LM+0.35,yi+0.05,"YOLOv8m (25.9M params) · 1024×1024 input · AdamW\nLR 0.0008→0.000008 cosine · 58 epochs (early stop)\nNVIDIA RTX 5080 · ~1.5 h training",17,"#222")
yi=panel(X2,y3,CW,2.35,"7  Conclusion & Future Work")
para(X2+0.35,yi+0.02,[
 "Synthetic-trained model transfers to real 4K photos (F1 0.822).",
 "Next: more real crack samples, test-time augmentation, live-camera deployment."],52,15.5,bullet=True,lh=0.33)
ax.add_patch(Rectangle((0,23.0),W,0.39,fc=NAVY,ec="none"))
T(W/2,23.19,"Refs: Redmon et al., YOLO, CVPR 2016 · Jocher et al., Ultralytics YOLOv8 · Reinhard et al., Color Transfer, IEEE CG&A 2001 · Akyon et al., SAHI, ICIP 2022",13,"white","normal","center",va="center")
fig.savefig("/home/user/surface-detection-project/deliverables/Poster_A2.pdf")
fig.savefig("/tmp/claude-0/-home-user-surface-detection-project/32a729e6-2e51-55b4-9f98-6fcb4f99debc/scratchpad/poster_preview.png",dpi=55)
