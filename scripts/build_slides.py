"""Build eight scientific slides and an illustrated README pipeline."""
import base64
from html import escape
import json
from pathlib import Path
import re
import sys
from urllib.request import urlopen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.study import verify_study


def font_data():
    folder = ROOT / 'assets/fonts'
    folder.mkdir(parents=True, exist_ok=True)
    font = folder / 'ShantellSans.ttf'
    if not font.exists():
        url = 'https://api.github.com/repos/google/fonts/contents/ofl/shantellsans'
        with urlopen(url, timeout=30) as response:
            files = json.load(response)
        roman = next(f for f in files if f['name'].endswith('.ttf') and 'Italic' not in f['name'])
        license_file = next(f for f in files if f['name'] == 'OFL.txt')
        for source, destination in [(roman, font), (license_file, folder/'OFL.txt')]:
            with urlopen(source['download_url'], timeout=45) as response:
                destination.write_bytes(response.read())
    faces = {}
    for weight, name in [(400, 'Regular'), (650, 'SemiBold')]:
        static = folder / f'ShantellSans-{name}.ttf'
        if not static.exists():
            source = TTFont(font)
            axes = {axis.axisTag: axis.defaultValue for axis in source['fvar'].axes}
            axes['wght'] = weight
            instantiateVariableFont(source, axes, inplace=True).save(static)
        faces[weight] = base64.b64encode(static.read_bytes()).decode()
    return faces


def text(x, y, value, size=29, anchor='middle', weight=400):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(value)}</text>'


def box(x, y, w, h, lines, dashed=False, size=29):
    border = ' stroke-dasharray="9 7"' if dashed else ''
    result = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="white" stroke="black" stroke-width="2.5"{border}/>'
    for i, line in enumerate(lines):
        result += text(x+w/2, y+h/2+(i-(len(lines)-1)/2)*38+10, line, size)
    return result


def arrow(x1, y1, x2, y2):
    return f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="black" stroke-width="2.5" marker-end="url(#arrow)"/>'


def svg_start(width, height, label):
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}" xmlns="http://www.w3.org/2000/svg"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0 L10 5 L0 10" fill="none" stroke="black" stroke-width="1.5"/></marker><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse"><path d="M0 8 L8 0" stroke="black" stroke-width="1"/></pattern></defs>'


def pipeline():
    s = svg_start(1720, 730, 'Offline document indexing and online dense retrieval with optional reranking')
    s += text(0, 35, 'OFFLINE · document index', 25, 'start', 650)
    for x,w,lines in [(0,245,['News documents']), (310,290,['Token windows','1,024 / overlap 200']), (665,340,['Qwen3 embedding','0.6B · 1,024 dims']), (1070,300,['12,582 vectors','Qdrant index'])]:
        s += box(x,65,w,115,lines,size=26)
    for a,b in [(245,310),(600,665),(1005,1070)]: s += arrow(a,122,b-5,122)
    s += '<path d="M0 220H1720" stroke="black" stroke-width="1"/>'
    s += '<path d="M1370 122H1550V300H825V315" fill="none" stroke="black" stroke-width="2" marker-end="url(#arrow)"/>'
    s += text(0,275,'ONLINE · shared retrieval, alternative ranking methods',25,'start',650)
    steps=[(0,210,['Query']), (270,340,['Qwen3 embedding','query instruction']), (670,310,['Exact cosine search','top 300 chunks']), (1040,340,['MaxP aggregation','30 documents'])]
    for x,w,lines in steps: s += box(x,315,w,110,lines)
    for a,b in [(210,270),(610,670),(980,1040)]: s += arrow(a,370,b-5,370)
    s += '<path d="M1210 425 V465 H275 V490 M1210 465 H830 V490 M1210 465 H1390 V490" fill="none" stroke="black" stroke-width="2.5"/>'
    for x,lines in [(50,['E0 · Dense order']), (605,['E1 · BGE rerank']), (1160,['E2 · Qwen rerank'])]:
        s += box(x,490,450,85,lines)
        s += arrow(x+225,575,x+225,610)
        s += box(x+55,615,340,75,['Top 10 documents'])
    return s+'</svg>'


def dataset_diagram():
    s=svg_start(1720,690,'FinTMMBench corpus and question selection')
    s+=text(0,40,'FinTMMBench',38,'start',650)
    s+=box(0,95,380,150,['3,143 news documents'])+arrow(380,170,510,170)
    s+=box(520,95,430,150,['12,582 indexed chunks'])
    s+=box(0,340,310,140,['5,676 questions'])+arrow(310,410,395,410)
    s+=box(405,340,380,140,['1,574 news-only','resolved references'])
    s+='<path d="M785 410 H850 V315 H910 M850 410 V520 H910" fill="none" stroke="black" stroke-width="2.5"/>'
    s+=box(915,250,330,125,['314 dev','warmup / design'])
    s+=box(915,455,330,125,['1,260 test'])+arrow(1245,520,1320,520)
    s+=box(1330,455,380,125,['200 fixed test IDs'])
    s+=text(0,650,'Duplicate question text grouped before splitting · seed 42',29,'start')
    return s+'</svg>'


def quality_chart(rows):
    s=svg_start(1720,340,'Median document Recall@5 and MRR@10 across five runs')
    for panel,key,title,maximum in [(0,'recall@5','Recall@5',0.5),(890,'mrr@10','MRR@10',0.4)]:
        s+=text(panel,32,title,31,'start',650)
        left=panel+195
        for j,(label,m) in enumerate(rows):
            y=82+j*82
            s+=text(panel,y+18,label,24,'start')
            length=m[key]['median']/maximum*485
            fill=['white','url(#hatch)','black'][j]
            s+=f'<rect x="{left}" y="{y}" width="{length}" height="28" fill="{fill}" stroke="black" stroke-width="2"/>'
            s+=text(left+length+16,y+22,f"{m[key]['median']:.3f}",24,'start')
        s+=f'<path d="M{left} 65V295 H{left+485}" fill="none" stroke="black" stroke-width="1.5"/>'
        s+=text(left,327,'0',20)+text(left+485,327,str(maximum),20)
    return s+'</svg>'


def tradeoff_chart(bge, qwen):
    s=svg_start(1120,670,'Recall improvement versus added p95 latency relative to the paired dense baseline')
    x0,y0,w,h=120,540,780,430
    s+=f'<path d="M{x0} 65 V{y0}H990" fill="none" stroke="black" stroke-width="2.5"/>'
    for t in [0,4,8,12]:
        x=x0+t/12*w
        s+=f'<path d="M{x} {y0}v10" stroke="black"/>'+text(x,y0+46,str(t),25)
    for t in [0,5,10,15]:
        y=y0-t/15*h
        s+=f'<path d="M{x0-10} {y}h10" stroke="black"/>'+text(x0-28,y+8,str(t),25,'end')
    s+=text(560,638,'Added p95 latency (s)',30)
    s+=text(0,35,'Recall@5 gain (percentage points)',29,'start')
    for label,m,base in [('BGE',bge['E1'],bge['E0']),('Qwen',qwen['E2'],qwen['E0'])]:
        delta=m['delta_p95_ms']['median']/1000
        gain=(m['recall@5']['median']-base['recall@5']['median'])*100
        x=x0+delta/12*w; y=y0-gain/15*h
        x1=x0+m['delta_p95_ms']['q1']/1000/12*w
        x2=x0+m['delta_p95_ms']['q3']/1000/12*w
        y1=y0-(m['recall@5']['q1']-base['recall@5']['q1'])*100/15*h
        y2=y0-(m['recall@5']['q3']-base['recall@5']['q3'])*100/15*h
        # Whiskers show IQR on paired p95 cost; quality callouts use medians.
        s+=f'<path d="M{x1} {y}H{x2} M{x1} {y-9}v18 M{x2} {y-9}v18" stroke="black" stroke-width="3"/>'
        s+=f'<circle cx="{x}" cy="{y}" r="9" fill="black"/>'
        s+=text(x+24,y-24,label,32,'start',650)
        s+=text(x+24,y+16,f'+{gain:.3f} pp',25,'start')
    s+=text(850,80,'Higher quality',25)+text(850,118,'← less delay',25)
    return s+'</svg>'


def main():
    study=verify_study()
    b=study['comparisons']['bge']['summary']['s1024-o200']
    q=study['comparisons']['qwen']['summary']['s1024-o200']
    for metric in ('recall@5', 'mrr@10'):
        if b['E0'][metric] != q['E0'][metric]:
            raise ValueError('A shared quality baseline requires identical baseline summaries')
    rows=[('Baseline',b['E0']),('BGE',b['E1']),('Qwen',q['E2'])]
    table_rows=[('Baseline',b['E0']),('BGE-Reranker-V2-M3',b['E1']),('Qwen3-Reranker-0.6B',q['E2'])]
    question=re.search(r'Research question: (.+)',(ROOT/'REPORT.md').read_text(encoding='utf-8')).group(1)
    def cell(m,k,digits):
        v=m[k]
        return f"{v['median']:.{digits}f} <span>[{v['q3']-v['q1']:.{digits}f}]</span>"
    table=''.join('<tr><th>'+label+'</th>'+''.join('<td>'+cell(m,k,d)+'</td>' for k,d in [('recall@5',6),('mrr@10',6),('delta_p95_ms',1)])+'</tr>' for label,m in table_rows)
    sections=[
        ('Introduction','''<div class="intro"><h1>Financial News<br>Reranking</h1><p>Retrieval quality × deployment latency</p><div class="method-line"><span>Dense retrieval</span><i>→</i><span>BGE / Qwen reranking</span></div><p class="authors">Nguyễn Hoàng Đăng · Tô Minh Thắng · Lê Minh Đức</p></div>'''),
        ('Research question',f'''<blockquote>{escape(question)}</blockquote><div class="rq-line"><div><b>Change</b><p>Dense → reranking</p></div><div><b>Quality</b><p>Recall@5 · MRR@10</p></div><div><b>Cost</b><p>p95 latency · ms</p></div></div>'''),
        ('Pipeline',pipeline()),
        ('Datasets',dataset_diagram()),
        ('Results',quality_chart(rows)+f'''<div class="table-label">Median [IQR] · 5 runs × 200 questions / variant</div><table><thead><tr><th>Method</th><th>Recall@5</th><th>MRR@10</th><th>Paired Δp95 (ms)</th></tr></thead><tbody>{table}</tbody></table><div class="table-label">Re-run: python reproduce.py · raw responses of every run in results/</div>'''),
        ('Analysis',f'''<div class="analysis"><div>{tradeoff_chart(b,q)}</div><div class="analysis-text"><h3>Tradeoff</h3><p>Qwen: larger relevance gain,<br>lower added latency.</p><h3>Interpretation</h3><p>Two paired deployments.<br>No intrinsic speed ranking.</p><h3>Protocol</h3><p>5 runs · concurrency 1<br>20 dev warmups / variant</p></div></div>'''),
        ('Conclusion','''<div class="conclusion"><div class="decision"><h3>Recommendation</h3><h1>Use Qwen reranking</h1><p>if +3366.8 ms [59.4] at p95 is acceptable<br>+12.292 pp Recall@5<br>+0.117645 MRR@10</p></div><div class="limits"><h3>Do not rerank when</h3><ul><li>The latency budget is about one second</li><li>Dense retrieval is already good enough</li></ul><div class="rule"></div><h3>Limits</h3><ul><li>200 fixed news questions</li><li>Network + host restarts</li><li>Only the top 30 candidates are reranked</li><li>No answer-quality evaluation</li></ul></div></div>'''),
        ('Thanks','''<div class="thanks"><h1>Thank you.</h1><p>Questions & discussion</p><a href="https://github.com/zintomvn/financial-rag">github.com/zintomvn/financial-rag</a></div>''')]
    encoded=font_data()
    fontcss=''.join(f"@font-face{{font-family:Shantell;src:url(data:font/ttf;base64,{data}) format('truetype');font-weight:{weight};font-style:normal;font-display:block}}" for weight,data in encoded.items())
    # A fixed stage keeps chart labels and tables consistent on screen and in print.
    css=fontcss+'''*{box-sizing:border-box}html,body{margin:0;background:#fff;color:#000;font-family:Shantell,sans-serif}#viewport{width:100vw;height:100vh;overflow:hidden;position:relative}.stage{position:absolute;width:1920px;height:1080px;left:50%;top:50%;transform:translate(-50%,-50%) scale(var(--scale,1));transform-origin:center}.slide{position:absolute;inset:0;width:1920px;height:1080px;padding:70px 100px;visibility:hidden;opacity:0;pointer-events:none;background:white}.slide.active{visibility:visible;opacity:1;pointer-events:auto}h2{font-size:75px;font-weight:650;margin:0 0 52px;line-height:1.2;letter-spacing:-2px}h1{font-size:112px;font-weight:600;line-height:1.25;margin:0 0 35px}h3{font-size:34px;font-weight:650;margin:0 0 20px}p,li{font-size:31px;line-height:1.65;margin:0}svg{width:100%;display:block;font-family:Shantell,sans-serif}svg text{fill:black}a{color:black;text-decoration:none}.intro{padding-top:35px}.intro>p{font-size:37px}.intro .authors{font-size:27px;margin-top:85px}.method-line{display:flex;align-items:center;gap:32px;margin-top:60px;font-size:34px}.method-line span{border:2.5px solid black;border-radius:9px;padding:25px 30px}.method-line i{font-style:normal;font-size:56px}blockquote{margin:45px 0 65px;padding:0;font-size:53px;line-height:1.65;max-width:1670px}.rq-line{display:grid;grid-template-columns:1fr 1fr 1fr;gap:55px;border-top:2px solid black;padding-top:35px}.rq-line b{font-size:32px}.rq-line p{font-size:29px;margin-top:16px}.table-label{font-size:27px;margin:24px 0 18px}table{border-collapse:collapse;width:100%;font-size:25px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:18px 15px;border-bottom:1px solid black;white-space:nowrap}thead{border-top:2.5px solid black;border-bottom:2px solid black}thead th{font-weight:650;font-size:25px}tbody th{font-weight:450}td span{font-size:23px}.analysis{display:grid;grid-template-columns:1120px 1fr;gap:40px;align-items:center}.analysis-text h3{margin-top:40px}.analysis-text p{font-size:29px}.conclusion{display:grid;grid-template-columns:1.15fr 1fr;gap:90px;padding-top:20px;align-items:start}.decision{border:3px solid black;border-radius:8px;padding:48px}.decision h1{font-size:70px;margin:24px 0 40px}.decision p{font-size:34px;line-height:1.8}.limits{padding-top:25px}.limits ul{margin:0;padding-left:36px}.limits li{margin:18px 0;font-size:30px}.rule{border-top:2px solid black;margin:40px 0}.limits p{font-size:28px}.thanks{text-align:center;padding-top:160px}.thanks h1{font-size:150px}.thanks p{font-size:40px}.thanks a{display:inline-block;margin-top:95px;font-size:29px}.controls{position:fixed;right:14px;bottom:12px;display:flex;gap:8px;opacity:0;z-index:20}.controls:hover,.controls:focus-within{opacity:1}button{font:15px Shantell;background:white;color:black;border:1px solid black;border-radius:5px;padding:8px 13px;cursor:pointer}.editing [contenteditable=true]{outline:1px dashed black}@media(prefers-reduced-motion:reduce){*{transition:none!important}}@media print{@page{size:1920px 1080px;margin:0}html,body{width:1920px;background:white}.controls{display:none}#viewport{width:1920px;height:auto;overflow:visible}.stage{position:static;transform:none;width:1920px;height:auto}.slide{position:relative;visibility:visible;opacity:1;pointer-events:auto;break-after:page;page-break-after:always}.slide:last-child{break-after:auto;page-break-after:auto}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}'''
    content=''.join(f'<section class="slide {"active" if i==0 else ""}"><h2>{title}</h2>{body}</section>' for i,(title,body) in enumerate(sections))
    js='''let index=0;const slides=[...document.querySelectorAll('.slide')];function fit(){document.documentElement.style.setProperty('--scale',Math.min(innerWidth/1920,innerHeight/1080))}function go(d){index=Math.max(0,Math.min(slides.length-1,index+d));slides.forEach((s,i)=>s.classList.toggle('active',i===index));document.querySelector('#counter').textContent=(index+1)+' / '+slides.length}function edit(){const on=document.body.classList.toggle('editing');document.querySelectorAll('h1,h2,h3,p,li,blockquote,td,th').forEach(e=>e.contentEditable=on)}function save(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['<!doctype html>\\n'+document.documentElement.outerHTML],{type:'text/html'}));a.download='slides.html';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}addEventListener('resize',fit);addEventListener('keydown',e=>{if(e.target.isContentEditable)return;if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();go(1)}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();go(-1)}if(e.key.toLowerCase()==='e')edit()});fit();go(0);'''
    (ROOT/'slides.html').write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Financial News Reranking</title><style>{css}</style></head><body><main id="viewport"><div class="stage">{content}</div></main><nav class="controls"><button onclick="go(-1)" aria-label="Previous slide">←</button><button id="counter" onclick="go(1)"></button><button onclick="go(1)" aria-label="Next slide">→</button><button onclick="edit()">Edit (E)</button><button onclick="save()">Save HTML</button></nav><script>{js}</script></body></html>',encoding='utf-8')
    diagram=pipeline().replace('<defs>','<defs><style>'+fontcss+'text{font-family:Shantell,sans-serif}</style>',1)
    (ROOT/'docs/pipeline.svg').write_text(diagram,encoding='utf-8')
    print('Built 8 scientific slides and docs/pipeline.svg; embedded Shantell Sans.')


if __name__=='__main__':
    main()
