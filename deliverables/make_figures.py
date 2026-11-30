import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Polygon
import os
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"figures")
plt.rcParams["font.family"]=["Liberation Serif","DejaVu Serif"]
BL="#DCE4F2"; BE="#1B2A4A"; GO="#F6E7BE"; GR="#D5EBDD"; AC="#B8860B"
def blk(ax,x,y,w,h,t,fc=BL,fs=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=fc,ec=BE,lw=1.2))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs)
def arr(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=12,lw=1.3,color=BE))
def save(f,n): f.savefig(os.path.join(OUT,n),dpi=200,bbox_inches="tight",facecolor="white"); plt.close(f)

# Fig 3.1 Gantt
f,ax=plt.subplots(figsize=(7.2,3.2))
tasks=[("Problem study & literature review",1,3),("Photo capture & labelling",2,6),("Crop library & backgrounds",4,7),("Synthetic dataset generator (v2-v4)",5,9),("Model training & iteration",8,12),("Tiled inference & calibration",10,13),("Evaluation & report",12,15)]
for i,(n,s,e) in enumerate(tasks):
    ax.barh(i,e-s+1,left=s-0.5,color="#9AAFD0",ec=BE)
ax.set_yticks(range(len(tasks))); ax.set_yticklabels([t[0] for t in tasks],fontsize=9); ax.invert_yaxis()
ax.set_xticks(range(1,16)); ax.set_xlim(0.5,15.5); ax.set_xlabel("Semester week",fontsize=9)
for x,l in [(8,"Mid-semester review"),(15,"Final review")]:
    ax.axvline(x,color=AC,ls="--",lw=1); ax.text(x,-0.7,l,color=AC,fontsize=8,ha="center")
for s in ["top","right"]: ax.spines[s].set_visible(False)
save(f,"fig3_1_gantt.png")

# Fig 4.1 architecture
f,ax=plt.subplots(figsize=(7.4,2.3)); ax.set_xlim(0,14.8); ax.set_ylim(0,4.6); ax.axis("off")
names=["Phone photo\n(1864x4096 JPG)","Tiling\n(1024 px, 250 px\noverlap)","YOLOv8m\ndetector","Per-class\nfilters &\nthresholds","Containment\nNMS merge","Annotated\nimage + boxes"]
for i,n in enumerate(names):
    x=0.1+i*2.45; blk(ax,x,1.6,2.1,1.7,n,fc=GO if i==2 else (GR if i==5 else BL),fs=9)
    if i<5: arr(ax,x+2.1,2.45,x+2.45,2.45)
ax.text(7.4,0.7,"Inference pipeline (runs on a single NVIDIA RTX GPU)",ha="center",fontsize=9,style="italic")
ax.text(7.4,4.0,"Training data: synthetic images generated from real defect crops + clean tile backgrounds",ha="center",fontsize=9,color=AC)
save(f,"fig4_1_architecture.png")

# Fig 4.2 flowchart
f,ax=plt.subplots(figsize=(4.6,6.6)); ax.set_xlim(0,10); ax.set_ylim(0,15); ax.axis("off")
steps=[(13.7,"Start",GO),(12.2,"Load 4K photo",BL),(10.7,"Slice into 1024x1024 tiles\n(250 px overlap)",BL),(9.2,"YOLOv8m predicts boxes per tile",BL),(7.7,"Map boxes to full-image coordinates",BL)]
for y,t,c in steps: blk(ax,2,y-0.5,6,1.0,t,fc=c,fs=8.5)
for y in [13.2,11.7,10.2,8.7]: arr(ax,5,y-0.0,5,y-0.7)
arr(ax,5,7.2,5,6.5)
ax.add_patch(Polygon([[5,6.5],[8.2,5.5],[5,4.5],[1.8,5.5]],fc=GO,ec=BE,lw=1.2)); ax.text(5,5.5,"Score >= class\nthreshold?",ha="center",va="center",fontsize=8.5)
ax.text(8.5,5.7,"No: drop",fontsize=8,color="#B5473A")
arr(ax,5,4.5,5,3.8); ax.text(5.2,4.1,"Yes",fontsize=8)
blk(ax,2,2.8,6,1.0,"Optional chip size filter (demo mode)",fs=8.5); arr(ax,5,2.8,5,2.1)
blk(ax,2,1.1,6,1.0,"Per-class containment NMS",fs=8.5); arr(ax,5,1.1,5,0.5)
blk(ax,2,-0.5,6,1.0,"Draw boxes, save annotated image",fc=GR,fs=8.5)
save(f,"fig4_2_flowchart.png")

# Fig 4.3 synthetic pipeline
f,ax=plt.subplots(figsize=(7.4,3.0)); ax.set_xlim(0,14.8); ax.set_ylim(0,6); ax.axis("off")
blk(ax,0.1,3.9,2.8,1.4,"Real defect crops\n(alpha-masked)"); blk(ax,0.1,0.7,2.8,1.4,"Clean tile\nbackgrounds")
blk(ax,3.7,3.9,2.8,1.4,"Reinhard LAB\ncolour transfer"); blk(ax,3.7,0.7,2.8,1.4,"Placement rules\n(chips: corner 65%,\nedge 35%)",fs=9)
blk(ax,7.3,2.3,2.8,1.4,"Composite +\nfeathered blend",fc=GO); blk(ax,7.3,0.1,2.8,1.4,"Unlabelled\ndistractors",fs=9)
blk(ax,11.0,2.3,3.6,1.4,"YOLO images +\nlabels (train/val)",fc=GR)
arr(ax,2.9,4.6,3.7,4.6); arr(ax,6.5,4.6,7.3,3.4); arr(ax,2.9,1.4,3.7,1.4); arr(ax,6.5,1.4,7.3,2.6); arr(ax,8.7,1.5,8.7,2.3); arr(ax,10.1,3.0,11.0,3.0)
save(f,"fig4_3_synthetic.png")

# Fig 4.4 tiling
f,ax=plt.subplots(figsize=(6.4,3.2)); ax.set_xlim(0,4096); ax.set_ylim(1864,0); ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Rectangle((0,0),4096,1864,fc="#E4E0D6",ec="k",lw=1.5))
step=774; xs=[0,774,1548,2322,3072]; ys=[0,774,840]
cols=["#2E7D5B","#3B5B92","#B8860B"]
k=0
for yi,y in enumerate([0,840]):
    for xi,x in enumerate([0,774,1548,2322,3072]):
        ax.add_patch(Rectangle((x,y),1024,1024,fc="none",ec=cols[(xi+yi)%3],lw=1.6,ls="--"))
for (x,y,w,h) in [(500,300,260,40),(1700,1200,90,50),(2800,500,30,160),(3900,1000,40,90)]:
    ax.add_patch(Rectangle((x,y),w,h,fc="none",ec="#B5473A",lw=2))
ax.text(2048,1950,"4096 px",ha="center",fontsize=9); 
save(f,"fig4_4_tiling.png")

# Fig 6.1 per-class
f,ax=plt.subplots(figsize=(6.2,3.4))
cls=["Scratch","Chip","Crack","Overall"]; P=[92.9,85.7,55.6,84.8]; R=[76.5,87.8,55.6,79.8]; F1=[83.9,86.7,55.6,82.2]
x=np.arange(4); w=0.26
for off,v,c,l in [(-w,P,"#3B5B92","Precision"),(0,R,"#B8860B","Recall"),(w,F1,"#2E7D5B","F1 (x100)")]:
    b=ax.bar(x+off,v,w,color=c,label=l)
    for r,vv in zip(b,v): ax.text(r.get_x()+r.get_width()/2,vv+1,f"{vv:.1f}",ha="center",fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(cls); ax.set_ylim(0,112); ax.set_ylabel("Score (%)")
ax.legend(ncol=3,loc="upper center",frameon=False,fontsize=9)
for s in ["top","right"]: ax.spines[s].set_visible(False)
save(f,"fig6_1_perclass.png")

# Fig 6.2 calibration
f,ax=plt.subplots(figsize=(4.2,3.0))
b=ax.bar(["Single global\nthreshold","Per-class\nthresholds"],[0.798,0.822],color=["#9AAFD0","#2E7D5B"],width=0.5)
for r,v in zip(b,[0.798,0.822]): ax.text(r.get_x()+r.get_width()/2,v+0.003,f"{v:.3f}",ha="center",fontsize=10)
ax.set_ylim(0.7,0.85); ax.set_ylabel("Overall F1")
for s in ["top","right"]: ax.spines[s].set_visible(False)
save(f,"fig6_2_calibration.png")
print("figs ok")
