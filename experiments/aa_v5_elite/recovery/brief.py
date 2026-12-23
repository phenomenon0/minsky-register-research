"""Build a one-page, timestamped internal status note from aggregate receipts."""
from pathlib import Path
import sys,json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
root=Path(__file__).resolve().parent
out=Path(sys.argv[1])
final=len(sys.argv)>2 and sys.argv[2]=='final'
for face,stem in [('T','InterDisplay-Bold'),('M','Inter-SemiBold'),('R','Inter-Regular')]:
    fm.registerFont(TTFont(face,'/usr/share/fonts/rsms-inter-fonts/'+stem+'.ttf'))
s=json.loads((root/'results/q8/summary.json').read_bytes())
c=Canvas(str(out),pagesize=(612,792))
c.setTitle('Qwen3.5-9B • Training and Artificial Analysis evaluation')
c.setAuthor('Omen Minsky • Research notes')
ink='#172A32';muted='#485F67';accent='#006E66';pale='#EAF5F2';rule='#B9CBCB'
def t(x,y,msg,sz=10,f='R',col=ink,anchor='left'):
    c.setFillColor(HexColor(col)); c.setFont(f,sz)
    {'left':c.drawString,'mid':c.drawCentredString,'right':c.drawRightString}[anchor](x,792-y,msg)
def line(x,y,x2,y2,col=rule,thick=.65):
    c.setStrokeColor(HexColor(col));c.setLineWidth(thick);c.line(x,792-y,x2,792-y2)
def box(x,y,w,h,color,rad=4):
    c.setFillColor(HexColor(color));c.roundRect(x,792-y-h,w,h,rad,stroke=0,fill=1)
def para(y,msg,sz=10.7,width=520,x=46,lead=15):
    for l in simpleSplit(msg,'R',sz,width):
        t(x,y,l,sz)
        y+=lead
    return y
def link(x,y,label,path):
    t(x,y,label,8,'M',accent)
    w=fm.stringWidth(label,'M',8)
    line(x,y+2,x+w,y+2,accent,.35)
    url=path if path.startswith('https:') else (root/path).resolve().as_uri()
    c.linkURL(url,(x,792-y-4,x+w,792-y+9),relative=0)
    return x+w+14
def perc(x): return f"{100*x:.2f}%"
def title(y,text):
    t(46,y,text,16,'T')
box(46,31,15,4,accent,1)
t(69,37,'OMEN MINSKY   /   MODEL EVALUATION',8.5,'M',accent)
t(566,37,'DEC 19, 2026   /   RESULTS' if final else 'DEC 18, 2026   /   11:52 PM CST',8.5,'M',muted,'right')
t(45,80,'Qwen3.5-9B and the AA evaluation',29,'T')
para(106,'V3 finished both training epochs before the cloud interruption. We recovered the saved adapter. It followed changing job states well, but it showed no clear overall gain over stock Qwen on the 48 workflows or the public AA factual sample.' if final else 'V3 finished both training epochs. The original cloud workspace stopped during evaluation. We recovered the saved adapter and compared it with the unmodified model using the same tasks, decoding limits and graders.')
line(46,151,566,151)
title(177,'How the three training runs relate')
t(46,195,'Each run trained a fresh adapter on the same frozen base. Counts show training rows after the length filter.',9.25,'R',muted)
box(206,212,200,31,ink,5)
t(306,232,'Qwen3.5-9B   /   frozen base',11,'M','#FFFFFF','mid')
line(306,243,306,258,accent,1.1)
line(128,258,484,258,accent,1.1)
for x,name,desc,count in [(128,'V1  ·  Prior specialist','Original execution examples','187 of 252 rows'),(306,'V2  ·  Archived','Added outside trajectories','820 of 916 rows'),(484,'V3  ·  Candidate','New teacher examples','386 of 625 rows')]:
    line(x,258,x,275,accent,1.1)
    line(x-3,271,x,275,accent,1.1);line(x+3,271,x,275,accent,1.1)
    box(x-82,279,164,70,pale if x==484 else '#F2F5F5',5)
    t(x,299,name,11,'M',accent if x==484 else ink,'mid')
    t(x,318,desc,9.1,'R',muted,'mid')
    t(x,337,count,10,'M',ink,'mid')
para(370,'V1 is the earlier specialist. V2 used downloaded examples. V3 excluded those and added new repair and science examples. Our 4,608-token training limit removed 239 complete examples from V3. We ran inference only and left the original data intact.',10.4)
title(434,'What the local tests show')
cols=[46,269,364,461,566]
for x,label in zip(cols,['48 workflows  /  Q8','Stock','V1','V3','V3 − stock']):
    t(x,455,label,9.1,'M',muted,'left' if x==46 else 'right')
line(46,463,566,463)
for i,(pol,label) in enumerate([('flat','Standard retry'),('compact','Compact retry'),('live','Live Python feedback')]):
    y=480+23*i
    t(46,y,label,10.2,'M' if i==0 else 'R')
    for x,a in zip(cols[1:4],['stock','v1','v3']):
        val=s['arms'][a].get(pol)
        t(x,y,perc(val['weighted_primary']) if val else 'Running',10.3,'M' if a=='v3' else 'R',ink if val else muted,'right')
    delta=s['paired'][f'v3_minus_stock_{pol}']['delta_pp']
    t(566,y,f'{delta:+.2f} pp' if delta else '0.00 pp',10.3,'M',accent,'right')
    line(46,y+7,566,y+7)
if final:
    bf=json.loads((root/'results/progress_bf16/paired.json').read_bytes())['flat']['scores_pct']
    n=[s['arms'][arm]['pairs']['both_correct'] for arm in ('v1','v3','stock')]
    para(554,f'Repair, terminal and numerical tasks carry weights of 10, 15 and 10. In BF16, standard retry scored {bf[1]:.2f}% for V3 and {bf[0]:.2f}% for stock. On the separate Q8 job check, V1 handled both states for {n[0]} of 16 jobs, V3 for {n[1]} and stock for {n[2]}.',10.4)
else:
    para(554,'These scores weight repair, terminal and numerical tasks by 10, 15 and 10. Stock and v3 tied on the primary comparison. On a separate job-state check, v3 gave 30 of 32 valid answers in BF16 and stock gave 13. Formatting accounted for many stock failures.',10.4)
if final:
    title(619,'Public AA-Omniscience v1.1')
    aa=json.loads((root/'omniscience_public/results/q8/summary.json').read_bytes())['arms']
    v=aa['v3']['counts']
    a=aa['stock']['counts']
    assert aa['stock']['omniscience_index']==aa['v3']['omniscience_index']
    para(639,f"Both scored {aa['v3']['omniscience_index']:.2f} on the 300 public questions. The index subtracts wrong answers from correct ones per 100 questions. V3 had {v['CORRECT']} correct and {v['INCORRECT']} wrong. Stock had {a['CORRECT']} correct and {a['INCORRECT']} wrong. Local blind review finished December 19. V1 was outside this comparison.",10.35)
else:
    title(619,'When to expect the public AA sample')
    para(640,'The RTX 3090 will answer 300 public questions each for stock and v3 after the historical run. Blind review should finish around 1–3 a.m. Central on December 19. That estimate uses local throughput of 135–159 tokens per second. Colab is checking v3 in BF16 separately.',10.35)
line(46,693,566,693,accent,1)
t(46,712,'SUMMARY',9,'M',accent)
para(730,'Keep stock as the default. Test a specialist trained only on independently verified actions. The full nine-benchmark AA Index requires private evaluations and has no scheduled date.',10)
x=46
for label,ref in [('Training audit','training/README.md'),('Q8 results','results/q8/summary.json'),('BF16 results','results/progress_bf16/paired.json' if final else 'results/bf16/summary.json'),('Public results' if final else 'Public protocol','omniscience_public/results/q8/summary.json' if final else 'omniscience_public/PREREG.md'),('AA methodology','https://artificialanalysis.ai/methodology/intelligence-benchmarking'),('Run notes','README.md')]:
    x=link(x,769,label,ref)
c.showPage();c.save()
