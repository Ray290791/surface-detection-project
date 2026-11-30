import json,subprocess,re
ent=json.load(open("toc_entries.json"))
n=int(re.search(r"Pages:\s+(\d+)",subprocess.run(["pdfinfo","Project_Report_Ray_Kapadia.pdf"],capture_output=True,text=True).stdout).group(1))
pages=[subprocess.run(["pdftotext","-f",str(i),"-l",str(i),"-layout","Project_Report_Ray_Kapadia.pdf","-"],capture_output=True,text=True).stdout for i in range(1,n+1)]
F=next(i for i,t in enumerate(pages) if "Surface Defect Detection – YOLOv8" in t)  # 0-based first main page
print("front pages",F,"total",n)
def roman(k):
    return ["i","ii","iii","iv","v","vi","vii","viii","ix","x","xi","xii","xiii","xiv","xv"][k-1]
out={}
def find(text,isheading):
    for i in range(F,n):
        for line in pages[i].splitlines():
            l=" ".join(line.split())
            if l.startswith(text) or (isheading and text.split("  ")[0]==l):
                return i-F+1
    return ""
for t in ent["toc"]:
    if t.startswith("Chapter"):
        key=t.split("  ")[0]; out["T::"+t]=find(key+"",True)
    else: out["T::"+t]=find(t,False)
for c in ent["lof"]+ent["lot"]: out["C::"+c]=find(c,False)
json.dump(out,open("toc_pages.json","w"),indent=0)
print([k for k,v in out.items() if v==""])
