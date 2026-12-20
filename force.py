"""An editable SVG. Axis labels display sigmoid(log-odds) without rescaling SHAP values."""
from html import escape
from math import exp

def force_svg(probability, base, phi, values, compact=False):
    w = 410 if compact else 990
    h = 154
    colors = ["#e71e56","#287fc2"]
    gray, ink = "#616879", "#242735"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
             f'<title>CLNM probability {probability:.3%}</title>',
             f'<rect width="{w}" height="{h}" fill="white"/>']
    def text(x,y,s,size=13,c=ink,bold=400):
        parts.append(f'<text x="{x:.2f}" y="{y}" text-anchor="middle" fill="{c}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{bold}">{escape(s)}</text>')
    def line(x,y,u,v,c):
        parts.append(f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" stroke="{c}"/>')
    def sigmoid(v):
        return 1/(1+exp(-v))

    phi = list(map(float,phi))
    base = float(base)
    margin = base+sum(phi)
    lo = margin-sum(v for v in phi if v>0)
    hi = margin-sum(v for v in phi if v<0)
    pad = 32 if compact else 52
    def axis(v):
        return pad + (w-2*pad)*(v-lo)/max(hi-lo, 1e-10)
    px,bx = axis(margin),axis(base)
    pl = min(max(74,px),w-74)
    bl = min(max(42,bx),w-42)
    if abs(pl-bl)<82:
        bl=pl+(88 if pl<w/2 else -88)
    text(pl-36,16,"higher →",14,colors[0])
    text(pl+36,16,"← lower",14,colors[1])
    text(pl,37,"f(x)",13,gray)
    text(pl,61,f"{probability:.3f}",18,ink,700)
    text(bl,37,"base value",13,gray)
    text(bl,60,f"{sigmoid(base):.3f}",13,gray)
    line(bl,63,bx,74,gray)
    line(2,74,w-2,74,gray)
    count = 5 if compact else 9
    for j in range(count+1):
        v=lo+(hi-lo)*j/count
        x=axis(v)
        if abs(x-pl)>53 and abs(x-bl)>45:
            text(x,60,f"{sigmoid(v):.3f}",12,gray)
            line(x,70,x,74,gray)
    titles=["Age","Sex","Histology","Size","Extension","Multifocality","M"]
    labels=[f"{n}: {v}" for n,v in zip(titles,values)]
    labels[4]=labels[4].replace(" / localized","").replace("Extrathyroidal extension","Extrathyroidal").replace("Capsular invasion only","Capsular invasion")
    order=sorted(range(7),key=lambda i:-abs(phi[i]))
    items=[]
    for k,d in enumerate((-1,1)):
        group=[i for i in order if d*phi[i]<0]
        if not group:
            continue
        c=colors[k]
        end=axis(lo if k==0 else hi)
        parts.append(f'<defs><linearGradient id="g{k}" x2="0" y2="1"><stop stop-color="{c}" stop-opacity=".32"/><stop offset="1" stop-color="{c}" stop-opacity="0"/></linearGradient></defs>')
        parts.append(f'<polygon fill="url(#g{k})" points="{px},100 {end},100 {end+18*d},123 {px},123"/>')
        tip,inside=margin,0
        for j,i in enumerate(group):
            a,b=axis(tip),axis(tip-phi[i])
            next_width=abs(axis(tip-phi[i]-phi[group[j+1]])-b) if j+1<len(group) else 20
            outside=min(6,.35*abs(a-b),.35*next_width)
            pts=[(a,82),(b,82),(b-d*outside,91),(b,100),(a,100),(a-d*inside,91)]
            p=" ".join(f"{u:.3f},{v}" for u,v in pts)
            parts.append(f'<polygon fill="{c}" stroke="white" stroke-opacity=".65" stroke-width="{min(1.4,abs(a-b)*.22)}" points="{p}"><title>{escape(labels[i])} ({phi[i]:+.3f})</title></polygon>')
            items.append((j==0,abs(phi[i]),(a+b)/2,i,c))
            tip-=phi[i]
            inside=outside
    line(pl,64,px,74,ink)
    line(px,74,px,103,ink)
    # Pack labels in segment order. Small contributions remain available in the table.
    used=0
    shown=[]
    for _,_,pos,i,c in sorted(items,reverse=True):
        length=7.2*len(labels[i])+18
        if used+length>w-10 or len(shown)>=(3 if compact else 5):
            continue
        shown.append([pos,i,c,length,0])
        used+=length
    shown.sort()
    cursor=4
    for s in shown:
        s[4]=max(s[0],cursor+s[3]/2)
        cursor=s[4]+s[3]/2
    cursor=w-4
    for s in reversed(shown):
        s[4]=min(s[4],cursor-s[3]/2)
        cursor=s[4]-s[3]/2
    for pos,i,c,length,center in shown:
        anchor=min(max(pos,center-length*.37),center+length*.37)
        line(pos,100,anchor,114,c)
        line(anchor,114,anchor,119,c)
        text(center,135,labels[i],13,c)
    return "".join(parts)+"</svg>"

