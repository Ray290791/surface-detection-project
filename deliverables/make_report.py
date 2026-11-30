import os, sys, json
from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE=os.path.dirname(os.path.abspath(__file__)); FIG=os.path.join(HERE,"figures")
PAGES=json.load(open(os.path.join(HERE,"toc_pages.json"))) if os.path.exists(os.path.join(HERE,"toc_pages.json")) else {}
NAVY=RGBColor(0x1B,0x2A,0x4A)
TITLE="Automated Surface Defect Detection on Ceramic Tiles using YOLOv8, Synthetic Data and Tiled Inference"
SHORT="Surface Defect Detection – YOLOv8"
NAME="Ray Kapadia"; APPID="2512954"; GUIDE="Naresh Kaushik"
COURSE="Pinnacle 3"; DEGREE="Bachelor of Technology in Computer Science, Artificial Intelligence and Robotics"
SCHOOL="UGDX"; UNI="Atlas Skilltech University"; CITY="BKC"; SEM="Odd Semester 2026–27"

doc=Document()
sec=doc.sections[0]
def setpage(s):
    s.page_width=Cm(21); s.page_height=Cm(29.7)
    s.left_margin=Inches(1.5); s.right_margin=Inches(1); s.top_margin=Inches(1); s.bottom_margin=Inches(1)
setpage(sec)

def fontify(style,name="Times New Roman",size=12,bold=None,italic=None,color=None):
    f=style.font; f.name=name; f.size=Pt(size)
    if bold is not None: f.bold=bold
    if italic is not None: f.italic=italic
    if color is not None: f.color.rgb=color
    rpr=style.element.get_or_add_rPr(); rf=rpr.find(qn('w:rFonts'))
    if rf is None: rf=OxmlElement('w:rFonts'); rpr.append(rf)
    for a in ('w:asciiTheme','w:hAnsiTheme','w:eastAsiaTheme','w:cstheme'):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    for a in ('w:ascii','w:hAnsi','w:eastAsia','w:cs'): rf.set(qn(a),name)
st=doc.styles
n=st['Normal']; fontify(n); n.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY; n.paragraph_format.line_spacing=1.5; n.paragraph_format.space_after=Pt(6)
h1=st['Heading 1']; fontify(h1,size=16,bold=True,color=NAVY); h1.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER; h1.paragraph_format.page_break_before=True; h1.paragraph_format.space_after=Pt(12); h1.paragraph_format.space_before=Pt(0); h1.paragraph_format.line_spacing=1.15
h2=st['Heading 2']; fontify(h2,size=13,bold=True,color=NAVY); h2.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT; h2.paragraph_format.space_before=Pt(12); h2.paragraph_format.space_after=Pt(4); h2.paragraph_format.keep_with_next=True; h2.paragraph_format.line_spacing=1.15
h3=st['Heading 3']; fontify(h3,size=12,bold=True,color=NAVY); h3.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT; h3.paragraph_format.space_before=Pt(8); h3.paragraph_format.space_after=Pt(3); h3.paragraph_format.keep_with_next=True; h3.paragraph_format.line_spacing=1.15
from docx.enum.style import WD_STYLE_TYPE
def newstyle(name,**kw):
    s=st.add_style(name,WD_STYLE_TYPE.PARAGRAPH); s.base_style=st['Normal']; return s
fh=newstyle('Front Heading'); fontify(fh,size=16,bold=True,color=NAVY); fh.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER; fh.paragraph_format.page_break_before=True; fh.paragraph_format.space_after=Pt(14); fh.paragraph_format.line_spacing=1.15
tc=newstyle('Table Caption'); fontify(tc,size=11,bold=True); tc.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER; tc.paragraph_format.keep_with_next=True; tc.paragraph_format.space_before=Pt(8); tc.paragraph_format.space_after=Pt(4); tc.paragraph_format.line_spacing=1.0
fc=newstyle('Figure Caption'); fontify(fc,size=11,italic=True); fc.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER; fc.paragraph_format.space_after=Pt(10); fc.paragraph_format.line_spacing=1.0
cd=newstyle('Code Block'); fontify(cd,name="Courier New",size=9); cd.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT; cd.paragraph_format.line_spacing=1.0; cd.paragraph_format.space_after=Pt(0)
for nm in ('TOC 1','TOC 2','TOC 3'):
    try: s=st[nm]
    except KeyError: s=st.add_style(nm,WD_STYLE_TYPE.PARAGRAPH); s.base_style=st['Normal']
    fontify(s,size=12); s.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT; s.paragraph_format.line_spacing=1.15; s.paragraph_format.space_after=Pt(2)
for nm,ind in (('TOC 2',0.5),('TOC 3',1.0)): st[nm].paragraph_format.left_indent=Inches(ind)
tf=newstyle('Table of Figures'); fontify(tf,size=12); tf.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT; tf.paragraph_format.line_spacing=1.15; tf.paragraph_format.space_after=Pt(2)

def shade(cell,hexcol):
    tcPr=cell._tc.get_or_add_tcPr(); sh=OxmlElement('w:shd'); sh.set(qn('w:val'),'clear'); sh.set(qn('w:color'),'auto'); sh.set(qn('w:fill'),hexcol); tcPr.append(sh)
def borders(tbl,col="8A8F9C"):
    tblPr=tbl._tbl.tblPr; b=OxmlElement('w:tblBorders')
    for e in ('top','left','bottom','right','insideH','insideV'):
        x=OxmlElement('w:'+e); x.set(qn('w:val'),'single'); x.set(qn('w:sz'),'4'); x.set(qn('w:space'),'0'); x.set(qn('w:color'),col); b.append(x)
    tblPr.append(b)
def add_run(p,text,bold=None,italic=None,size=None,color=None,hl=False,font=None):
    r=p.add_run(text)
    if bold is not None: r.bold=bold
    if italic is not None: r.italic=italic
    if size: r.font.size=Pt(size)
    if color is not None: r.font.color.rgb=color
    if hl:
        rPr=r._r.get_or_add_rPr(); h=OxmlElement('w:highlight'); h.set(qn('w:val'),'yellow'); rPr.append(h)
    if font: r.font.name=font
    return r
def P(text="",style=None,align=None,bold=None,italic=None,size=None,after=None,keep=False):
    p=doc.add_paragraph(style=style)
    if text: add_run(p,text,bold=bold,italic=italic,size=size)
    if align is not None: p.alignment=align
    if after is not None: p.paragraph_format.space_after=Pt(after)
    if keep: p.paragraph_format.keep_with_next=True
    return p
TOC=[]  # (level,text)
LOF=[]; LOT=[]
def CH(num,title):
    p=doc.add_paragraph(style='Heading 1'); add_run(p,f"Chapter {num}"); p.add_run().add_break(); add_run(p,title)
    TOC.append((1,f"Chapter {num}  {title}",f"Chapter {num}"))
def UH(title):  # unnumbered heading 1 (References, Appendix)
    p=doc.add_paragraph(style='Heading 1'); add_run(p,title); TOC.append((1,title,title))
def H2(t): doc.add_paragraph(t,style='Heading 2'); TOC.append((2,t,t))
def H3(t): doc.add_paragraph(t,style='Heading 3'); TOC.append((3,t,t))
def B(items):
    for t in items:
        p=doc.add_paragraph(style='Normal'); p.paragraph_format.left_indent=Inches(0.35); p.paragraph_format.first_line_indent=Inches(-0.2)
        add_run(p,"•  "+t)
def FIGURE(fn,cap,width=5.5):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next=True; p.paragraph_format.line_spacing=1.0
    p.add_run().add_picture(os.path.join(FIG,fn),width=Inches(width))
    doc.add_paragraph(cap,style='Figure Caption'); LOF.append(cap)
def TABLE(cap,headers,rows,widths,aligns=None,small=False):
    if cap: doc.add_paragraph(cap,style='Table Caption'); LOT.append(cap)
    t=doc.add_table(rows=1+len(rows),cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; borders(t); t.autofit=False
    aligns=aligns or ['c']*len(headers)
    tw=sum(widths)
    tblPr=t._tbl.tblPr; tw_=OxmlElement('w:tblW'); tw_.set(qn('w:w'),str(int(tw*1440))); tw_.set(qn('w:type'),'dxa')
    for old in tblPr.findall(qn('w:tblW')): tblPr.remove(old)
    tblPr.append(tw_)
    lay=OxmlElement('w:tblLayout'); lay.set(qn('w:type'),'fixed'); tblPr.append(lay)
    for ci,wd in enumerate(widths): t.columns[ci].width=Inches(wd)
    for ri in range(len(rows)+1):
        for ci in range(len(headers)):
            c=t.cell(ri,ci); c.width=Inches(widths[ci])
            if ci==0:
                trPr=t.rows[ri]._tr.get_or_add_trPr(); cs=OxmlElement('w:cantSplit'); trPr.append(cs)
            txt=headers[ci] if ri==0 else rows[ri-1][ci]
            p=c.paragraphs[0]; p.paragraph_format.keep_with_next=(ri<len(rows)); p.paragraph_format.line_spacing=1.0; p.paragraph_format.space_after=Pt(2); p.paragraph_format.space_before=Pt(2)
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER if (ri==0 or aligns[ci]=='c') else WD_ALIGN_PARAGRAPH.LEFT
            r=p.add_run(str(txt)); r.font.size=Pt(10.5 if small else 11)
            if ri==0: r.bold=True; r.font.color.rgb=RGBColor(255,255,255); shade(c,"1B2A4A")
            elif ri%2==0: shade(c,"F5F7FB")
    sp=doc.add_paragraph(); sp.paragraph_format.space_after=Pt(4); sp.paragraph_format.line_spacing=0.8
    return t
def CODE(lines):
    for l in lines:
        p=doc.add_paragraph(style='Code Block'); p.paragraph_format.left_indent=Inches(0.2)
        pPr=p._p.get_or_add_pPr(); sh=OxmlElement('w:shd'); sh.set(qn('w:val'),'clear'); sh.set(qn('w:color'),'auto'); sh.set(qn('w:fill'),'F2F2F2'); pPr.append(sh)
        p.add_run(l)
    sp=doc.add_paragraph(); sp.paragraph_format.space_after=Pt(4)
def EQ(text,num):
    p=doc.add_paragraph(); p.paragraph_format.line_spacing=1.3
    p.paragraph_format.tab_stops.add_tab_stop(Inches(2.7),WD_TAB_ALIGNMENT.CENTER); p.paragraph_format.tab_stops.add_tab_stop(Inches(5.9),WD_TAB_ALIGNMENT.RIGHT)
    p.alignment=WD_ALIGN_PARAGRAPH.LEFT
    p.add_run("\t"+text+"\t("+num+")")
def field(p,instr,result=""):
    r=p.add_run(); fc_=OxmlElement('w:fldChar'); fc_.set(qn('w:fldCharType'),'begin'); r._r.append(fc_)
    r=p.add_run(); it=OxmlElement('w:instrText'); it.set(qn('xml:space'),'preserve'); it.text=instr; r._r.append(it)
    r=p.add_run(); fc_=OxmlElement('w:fldChar'); fc_.set(qn('w:fldCharType'),'separate'); r._r.append(fc_)
    r=p.add_run(result)
    r=p.add_run(); fc_=OxmlElement('w:fldChar'); fc_.set(qn('w:fldCharType'),'end'); r._r.append(fc_)
def pgnum_footer(s):
    s.footer.is_linked_to_previous=False
    p=s.footer.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.text=""
    field(p,"PAGE","1")
    for r in p.runs: r.font.name="Times New Roman"; r.font.size=Pt(10)
def pgfmt(s,fmt,start=1):
    sp=s._sectPr; for_ = sp.find(qn('w:pgNumType'))
    if for_ is None: for_=OxmlElement('w:pgNumType'); sp.append(for_)
    for_.set(qn('w:fmt'),fmt); for_.set(qn('w:start'),str(start))
pgfmt(sec,'lowerRoman',1); pgnum_footer(sec)

# ---------- COVER ----------
P("",after=24)
p=P(TITLE,align=WD_ALIGN_PARAGRAPH.CENTER,bold=True,size=20,after=14); p.paragraph_format.line_spacing=1.2
for r in p.runs: r.font.color.rgb=NAVY
P("A Project Report",align=WD_ALIGN_PARAGRAPH.CENTER,italic=True,size=15,after=8)
P("submitted in partial fulfilment of the requirements of",align=WD_ALIGN_PARAGRAPH.CENTER,size=12,after=4)
P(COURSE,align=WD_ALIGN_PARAGRAPH.CENTER,bold=True,size=15,after=4)
P("for the degree of",align=WD_ALIGN_PARAGRAPH.CENTER,size=12,after=4)
P(DEGREE,align=WD_ALIGN_PARAGRAPH.CENTER,bold=True,size=14,after=18)
p=P("Submitted by",align=WD_ALIGN_PARAGRAPH.CENTER,bold=True,size=13,after=6)
for r in p.runs: r.font.color.rgb=NAVY
TABLE("",["S. No.","Name","App ID"],[["1",NAME,APPID]],[0.8,3.2,2.0])
# remove empty caption paragraph generated above
p=P("Under the guidance of",align=WD_ALIGN_PARAGRAPH.CENTER,bold=True,size=13,after=2)
for r in p.runs: r.font.color.rgb=NAVY
P(GUIDE,align=WD_ALIGN_PARAGRAPH.CENTER,size=14,after=18)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(0); p.paragraph_format.line_spacing=1.0; p.add_run().add_break(); p.add_run().add_break(); p.add_run().add_break(); p.add_run().add_break(); p.add_run().add_break()  # blank space for the university logo
P(SCHOOL,align=WD_ALIGN_PARAGRAPH.CENTER,size=14,after=2)
P(f"{UNI}, {CITY}",align=WD_ALIGN_PARAGRAPH.CENTER,size=14,after=2)
P(SEM,align=WD_ALIGN_PARAGRAPH.CENTER,size=14,after=2)

# ---------- CERTIFICATE ----------
doc.add_paragraph("CERTIFICATE",style='Front Heading')
P(f"This is to certify that the project report entitled “{TITLE}” submitted by {NAME} (App ID {APPID}) is a bonafide record of the work carried out by him/her under my supervision during {SEM}, in partial fulfilment of the requirements of {COURSE}.".replace("him/her","the student"))
P("",after=30)
P("____________________________________________",align=WD_ALIGN_PARAGRAPH.LEFT,after=0)
P("Project Guide",align=WD_ALIGN_PARAGRAPH.LEFT,after=0); P(GUIDE,align=WD_ALIGN_PARAGRAPH.LEFT,after=18)
P("Date: ______________          Place: ______________",align=WD_ALIGN_PARAGRAPH.LEFT)

# ---------- DECLARATION ----------
doc.add_paragraph("DECLARATION",style='Front Heading')
P(f"I declare that this report, “{TITLE}”, is my own original work carried out during {SEM}. Wherever the work of others has been used, it has been properly cited. The results reported have been obtained by me and have not been fabricated or copied. This work has not been submitted elsewhere for any other degree or course.")
P("Use of AI tools: I used Claude (an AI assistant developed by Anthropic) for debugging support and for drafting and formatting this report. All content, results and numbers were reviewed and verified by me against my project files, and I take full responsibility for it.")
P("Similarity index: 0% (plagiarism detection) using Copyleaks (report attached in Appendix C). The same Copyleaks report shows an AI-content detection result of 17% for this document, which is consistent with the use of AI tools declared above.")
P("",after=6)
TABLE("",["S. No.","Name","App ID","Signature"],[["1",NAME,APPID,""]],[0.8,2.4,1.4,1.8])

# ---------- ACKNOWLEDGEMENT ----------
doc.add_paragraph("ACKNOWLEDGEMENT",style='Front Heading')
P(f"I would like to express my sincere gratitude to my project guide, {GUIDE}, for his guidance, feedback and encouragement throughout this project. His suggestions on evaluating the model on real photographs, rather than only on generated images, shaped the direction of this work.")
P(f"I thank {SCHOOL} and {UNI}, {CITY}, for providing the academic environment and the computing resources used for training. I am also grateful to my family and friends for their support while I captured tile photographs, labelled defects and iterated on the model.")

# ---------- ABSTRACT ----------
doc.add_paragraph("ABSTRACT",style='Front Heading')
P("Surface defects such as scratches, chips and cracks reduce the quality and value of ceramic tiles, yet inspection is still largely manual, slow and subjective. Automated detection is difficult because defects are tiny compared with a full photograph, and labelled defect images are expensive to collect. This project built an end-to-end computer-vision system that detects and localises scratches, chips and cracks on ceramic tiles from ordinary phone photographs. A library of 423 real defect crops and 45 clean tile backgrounds was used to procedurally generate 1,800 training and 200 validation images, with chips constrained to tile edges and corners, Reinhard colour transfer for realism, and unlabelled distractors to suppress false alarms. A YOLOv8m detector was trained at 1024 × 1024 pixels using the AdamW optimiser with cosine learning-rate decay on an NVIDIA RTX 5080 GPU. For 1864 × 4096 pixel photographs, a sliding-window tiled inference engine with per-class containment non-maximum suppression and per-class confidence thresholds preserves hairline defects and avoids duplicate detections at tile seams. On 16 unseen, hand-labelled real 4K photographs, the system achieved an overall precision of 84.8%, recall of 79.8% and F1-score of 0.822, with class-wise F1-scores of 0.839 (scratch), 0.867 (chip) and 0.556 (crack). Per-class threshold calibration alone improved the overall F1-score from 0.798 to 0.822 without retraining. The project shows that a detector trained mainly on synthetic data can transfer to real photographs, and identifies crack detection and more real training data as the main directions for future work.")
p=P(""); add_run(p,"Keywords: ",bold=True); p.add_run("surface defect detection; YOLOv8; synthetic data generation; tiled inference; ceramic tiles; object detection")

# ---------- TOC / LOF / LOT placeholders (filled after build) ----------
doc.add_paragraph("TABLE OF CONTENTS",style='Front Heading'); TOC_ANCHOR=doc.add_paragraph()
doc.add_paragraph("LIST OF FIGURES",style='Front Heading'); LOF_ANCHOR=doc.add_paragraph()
doc.add_paragraph("LIST OF TABLES",style='Front Heading'); LOT_ANCHOR=doc.add_paragraph()

doc.add_paragraph("LIST OF ABBREVIATIONS",style='Front Heading')
abbr=[("AdamW","Adam optimiser with decoupled weight decay"),("CNN","Convolutional Neural Network"),("CPU","Central Processing Unit"),("F1","Harmonic mean of precision and recall"),("FN","False Negative"),("FP","False Positive"),("GPU","Graphics Processing Unit"),("IoU","Intersection over Union"),("LAB","CIE L*a*b* colour space"),("NMS","Non-Maximum Suppression"),("RGBA","Red, Green, Blue, Alpha (transparency)"),("TP","True Positive"),("VRAM","Video Random Access Memory"),("YOLO","You Only Look Once")]
TABLE("",["Abbreviation","Full form"],[list(a) for a in abbr],[1.8,4.2],['l','l'])

# ---------- MAIN SECTION ----------
ms=doc.add_section(WD_SECTION.NEW_PAGE); setpage(ms); pgfmt(ms,'decimal',1)
ms.header.is_linked_to_previous=False; hp=ms.header.paragraphs[0]; hp.alignment=WD_ALIGN_PARAGRAPH.RIGHT
r=hp.add_run(SHORT); r.italic=True; r.font.size=Pt(10); r.font.name="Times New Roman"
ms.footer.is_linked_to_previous=False; pgnum_footer(ms)

exec(open(os.path.join(HERE,"report_content.py")).read())

# ---------- fill TOC/LOF/LOT ----------
def lead_line(anchor,left,page,style,indent=None):
    p=OxmlElement('w:p'); anchor._p.addprevious(p)
    from docx.text.paragraph import Paragraph
    pp=Paragraph(p,anchor._parent); pp.style=doc.styles[style]
    pp.paragraph_format.tab_stops.add_tab_stop(Inches(6.0),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
    r=pp.add_run(f"{left}\t{page}"); r.font.name="Times New Roman"; r.font.size=Pt(12)
    return pp
# TOC field wrapper: begin field in first paragraph, end in last (static result, updatable in Word)
def build_list(anchor,entries,style,instr,keyfn):
    first=None;last=None
    for e in entries:
        pg=PAGES.get(keyfn(e),"")
        lvl_style=style if style!='TOC' else f"TOC {e[0]}"
        pp=lead_line(anchor,e[1],pg,lvl_style)
        if first is None: first=pp
        last=pp
    if first is not None:
        r0=first.runs[0]._r
        for kind,txt in (('begin',None),('instr',instr),('sep',None)):
            rr=OxmlElement('w:r')
            if kind=='instr':
                it=OxmlElement('w:instrText'); it.set(qn('xml:space'),'preserve'); it.text=txt; rr.append(it)
            else:
                fcx=OxmlElement('w:fldChar'); fcx.set(qn('w:fldCharType'),'begin' if kind=='begin' else 'separate'); rr.append(fcx)
            r0.addprevious(rr)
        rr=OxmlElement('w:r'); fcx=OxmlElement('w:fldChar'); fcx.set(qn('w:fldCharType'),'end'); rr.append(fcx); last._p.append(rr)
    anchor._p.getparent().remove(anchor._p)
build_list(TOC_ANCHOR,TOC,'TOC','TOC \\o "1-3" \\h \\z \\u',lambda e:"T::"+e[1])
build_list(LOF_ANCHOR,[(0,c) for c in LOF],'Table of Figures','TOC \\h \\z \\t "Figure Caption,1"',lambda e:"C::"+e[1])
build_list(LOT_ANCHOR,[(0,c) for c in LOT],'Table of Figures','TOC \\h \\z \\t "Table Caption,1"',lambda e:"C::"+e[1])
json.dump({"toc":[e[1] for e in TOC],"lof":LOF,"lot":LOT},open(os.path.join(HERE,"toc_entries.json"),"w"))
out=os.path.join(HERE,"Project_Report_Ray_Kapadia.docx"); doc.save(out); print("saved",out,len(TOC),len(LOF),len(LOT))
