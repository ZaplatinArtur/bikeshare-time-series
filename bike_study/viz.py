"""Reproducible chart theme and plot helpers; all images use actual data."""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = '#F8F7F3'
INK = '#233643'
MUTED = '#64727A'
GRID = '#DADDD7'
COL = {'blue':'#226A76','teal':'#2F9C8B','red':'#C56A48','orange':'#CB9344','grey':'#87949A','grid':GRID}


def font(size, bold=False):
    names = ['arialbd.ttf' if bold else 'arial.ttf', 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf']
    for folder in [Path('C:/Windows/Fonts'), Path('/usr/share/fonts/truetype/dejavu')]:
        for name in names:
            p = folder / name
            if p.is_file(): return ImageFont.truetype(str(p), size)
    return ImageFont.truetype(names[1], size)


def base(title, subtitle='', height=610):
    im = Image.new('RGB', (1400,height), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((40,36,46,78),fill=COL['teal'])
    d.text((63,28),title,font=font(34,True),fill=INK)
    if subtitle: d.text((64,78),subtitle,font=font(19),fill=MUTED)
    return im,d


def nice_ticks(lo,hi):
    if hi<=lo: hi=lo+1
    step=(hi-lo)/4
    power=10**math.floor(math.log10(step))
    step=next(t*power for t in (1,2,2.5,5,10) if t*power>=step)
    return np.arange(math.floor(lo/step)*step, math.ceil(hi/step)*step+step*.1,step)


def _label(d, x, y, value, size=18, align='left', color=MUTED):
    s=str(value); f=font(size); width=d.textbbox((0,0),s,font=f)[2]
    if align=='center': x-=width/2
    if align=='right': x-=width
    d.text((round(x),round(y)),s,font=f,fill=color)


def line_chart(title, labels, curves, subtitle='', zero=False):
    im,d=base(title,subtitle)
    left,top,right,bottom=116,147,1335,463
    vals=np.concatenate([np.asarray(v,dtype=float)[np.isfinite(v)] for _,v,_ in curves])
    lo,hi=float(vals.min()),float(vals.max()); pad=max((hi-lo)*.04,.01)
    ticks=nice_ticks(0 if zero and lo>=0 else lo-pad,hi+pad)
    lo,hi=ticks[0],ticks[-1]
    n=len(labels)
    py=lambda v: bottom-(v-lo)/(hi-lo)*(bottom-top)
    px=lambda i: left+i/max(1,n-1)*(right-left)
    for v in ticks:
        y=py(v); d.line((left,y,right,y),fill=GRID,width=1)
        _label(d,left-14,y-10,f'{v:g}',align='right')
    for name,values,color in curves:
        segment=[]
        for i,v in enumerate(np.asarray(values,dtype=float)):
            if np.isfinite(v): segment.append((px(i),py(v)))
            else:
                if len(segment)>1: d.line(segment,fill=color,width=3)
                elif segment: d.ellipse((segment[0][0]-2,segment[0][1]-2,segment[0][0]+2,segment[0][1]+2),fill=color)
                segment=[]
        if len(segment)>1: d.line(segment,fill=color,width=3)
    for i in np.unique(np.rint(np.linspace(0,n-1,min(7,n))).astype(int)):
        s=str(labels[i]); _label(d,px(i),bottom+13,s,16,'center')
    x=left
    for name,_,color in curves:
        d.line((x,555,x+32,555),fill=color,width=5)
        _label(d,x+42,543,name,18,color=INK)
        x+=max(200,d.textbbox((0,0),name,font=font(18))[2]+88)
    return im


def bar_chart(title,labels,values,subtitle=''):
    im,d=base(title,subtitle,650)
    left,top,right,bottom=364,138,1277,570
    vals=np.asarray(values,dtype=float); maxv=nice_ticks(0,float(vals.max())*1.12)[-1]
    for v in nice_ticks(0,maxv):
        x=left+(right-left)*v/maxv
        d.line((x,top,x,bottom),fill=GRID,width=1)
        _label(d,x,bottom+13,f'{v:g}',16,'center')
    row=(bottom-top)/len(vals)
    for i,(name,v) in enumerate(zip(labels,vals)):
        y=top+i*row
        _label(d,left-18,y+row/2-11,name,20,'right',INK)
        x=left+(right-left)*v/maxv
        d.rectangle((left,y+7,x,y+row-7),fill=COL['teal'] if i==0 else '#AEC3BF')
        _label(d,x+12,y+row/2-11,f'{v:.2f}',19,color=INK)
    _label(d,right,bottom+41,'MAE, аренд/час',16,'right')
    return im


def heatmap(values):
    im,d=base('Недельный ритм спроса','Среднее число аренд · история до первого проверочного окна',640)
    a=np.asarray(values,dtype=float); vmax=float(np.nanmax(a)); vmin=float(np.nanmin(a)); left,top,cw,ch=145,137,48,56
    days=['Пн','Вт','Ср','Чт','Пт','Сб','Вс']
    for i,day in enumerate(days):
        _label(d,left-20,top+i*ch+14,day,21,'right',INK)
        for j,v in enumerate(a[i]):
            q=float(np.clip((v-vmin)/max(1,vmax-vmin),0,1)); color=tuple(round(p+(r-p)*q) for p,r in zip((232,240,232),(24,99,111)))
            x,y=left+j*cw,top+i*ch
            d.rounded_rectangle((x+1,y+1,x+cw-2,y+ch-2),radius=3,fill=color)
    for j in range(0,24,2): _label(d,left+(j+.5)*cw,top+7*ch+8,str(j),16,'center')
    for k in range(100):
        q=k/99; c=tuple(round(p+(r-p)*q) for p,r in zip((232,240,232),(24,99,111)))
        d.rectangle((left+k*4,585,left+k*4+4,601),fill=c)
    _label(d,left,608,f'{vmin:.0f}',16); _label(d,left+400,608,f'{vmax:.0f}',16,'right')
    _label(d,1320,587,'Час суток · аренд/час',17,'right')
    return im


def diagnostics(actual, predicted):
    """Scatter and error distribution on the same non-overlapping test hours."""
    actual,predicted=np.asarray(actual,float),np.asarray(predicted,float)
    err=actual-predicted
    im,d=base('Диагностика прогноза Ridge','192 наблюдения из восьми декабрьских окон',650)
    left,top,right,bottom=115,175,650,535
    d.text((left,123),'Факт и прогноз',font=font(25,True),fill=INK)
    mx=nice_ticks(0,max(actual.max(),predicted.max())*1.05)[-1]
    for tick in nice_ticks(0,mx):
        x=left+(right-left)*tick/mx; y=bottom-(bottom-top)*tick/mx
        d.line((x,top,x,bottom),fill=GRID); d.line((left,y,right,y),fill=GRID)
        _label(d,x,bottom+10,f'{tick:g}',16,'center'); _label(d,left-12,y-10,f'{tick:g}',16,'right')
    d.line((left,bottom,right,top),fill=COL['orange'],width=3)
    for a,p in zip(actual,predicted):
        x=left+(right-left)*a/mx; y=bottom-(bottom-top)*p/mx
        d.ellipse((x-3,y-3,x+3,y+3),fill=COL['blue'])
    _label(d,right,580,'Фактические аренды/час',17,'right'); _label(d,left,151,'Прогноз, аренд/час',16)
    l,t,r,b=805,175,1325,535
    d.text((l,123),'Распределение ошибок',font=font(25,True),fill=INK)
    count,edges=np.histogram(err,bins=18); ticks=nice_ticks(0,max(count)*1.1); ymax=ticks[-1]
    _label(d,l,151,'Число часов',16)
    for tick in ticks:
        yy=b-(b-t)*tick/ymax
        d.line((l,yy,r,yy),fill=GRID,width=1)
        _label(d,l-12,yy-10,f'{tick:g}',16,'right')
    for i,c in enumerate(count):
        x=l+i*(r-l)/len(count); x2=l+(i+1)*(r-l)/len(count)
        d.rectangle((x+2,b-c/ymax*(b-t),x2-2,b),fill=COL['teal'])
    xx=l+(r-l)*(-edges[0])/(edges[-1]-edges[0]); d.line((xx,t,xx,b),fill=COL['red'],width=3)
    for v in np.linspace(edges[0],edges[-1],5): _label(d,l+(r-l)*(v-edges[0])/(edges[-1]-edges[0]),b+10,f'{v:.0f}',16,'center')
    _label(d,r,580,'Факт − прогноз, аренд/час',17,'right')
    return im
