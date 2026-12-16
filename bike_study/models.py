"""Eight forecasting methods with chronological tuning."""
import numpy as np
import pandas as pd

def arima_110(a,h):
    d=np.diff(a[-24*90:]); X=np.column_stack([np.ones(len(d)-1),d[:-1]])
    c,phi=np.linalg.lstsq(X,d[1:],rcond=None)[0]; last=float(a[-1]); delta=float(d[-1]); out=[]
    for _ in range(h): delta=c+phi*delta; last+=delta; out.append(last)
    return np.maximum(0,np.asarray(out))
def harmonic(a,h):
    n=len(a); start=max(0,n-24*84)
    def design(t):
        cols=[np.ones(len(t))]
        for period,ks in [(24,(1,2,3)),(168,(1,2))]:
            for k in ks: cols.extend([np.sin(2*np.pi*k*t/period),np.cos(2*np.pi*k*t/period)])
        return np.column_stack(cols)
    beta=np.linalg.lstsq(design(np.arange(start,n)),a[start:],rcond=None)[0]
    return np.maximum(0,design(np.arange(n,n+h))@beta)
def ridge_direct(a,observed_mask,h):
    n=len(a); start=max(168,n-24*240); start=((start+23)//24)*24
    pred=[]; selected=[]; lags=np.array([1,2,3,24,25,48,168])
    for step in range(h):
        o=np.arange(start,n-step,24); o=o[observed_mask[o+step]]
        def features(t):
            x=a[t[:,None]-lags]; same_week=a[t+step-168,None]
            dow=(5+t//24)%7; one=np.eye(7)[dow]
            cyc=np.column_stack([np.sin(2*np.pi*t/(24*365.25)),np.cos(2*np.pi*t/(24*365.25))])
            return np.column_stack([x,same_week,one,cyc])
        X=features(o); target=a[o+step]; boundary=n-24*28
        tr=o+step<boundary; va=o>=boundary
        if tr.sum()<30 or va.sum()<3: raise ValueError('Недостаточно окон внутренней проверки Ridge')
        mu0=X[tr].mean(0); scale0=X[tr].std(0); scale0[scale0<1e-10]=1
        ztr=(X[tr]-mu0)/scale0; zv=(X[va]-mu0)/scale0; mean0=target[tr].mean()
        scores=[]
        for alpha in (1.,20.,100.):
            b=np.linalg.solve(ztr.T@ztr+alpha*np.eye(ztr.shape[1]),ztr.T@(target[tr]-mean0))
            scores.append(float(np.mean(np.abs(target[va]-(mean0+zv@b)))))
        alpha=(1.,20.,100.)[int(np.argmin(scores))]; selected.append(alpha)
        mu=X.mean(0); scale=X.std(0); scale[scale<1e-10]=1
        Z=(X-mu)/scale; target_mean=target.mean()
        beta=np.linalg.solve(Z.T@Z+alpha*np.eye(Z.shape[1]),Z.T@(target-target_mean))
        z=(features(np.array([n]))-mu)/scale; pred.append(target_mean+float((z@beta)[0]))
    return np.maximum(0,np.asarray(pred)),selected
def mlp_direct(a,observed_mask,h,seed=2026,steps=300,context=168):
    n=len(a); start=max(context,n-24*240); start=((start+23)//24)*24
    origins=np.arange(start,n-h+1,24)
    origins=np.array([o for o in origins if observed_mask[o:o+h].all()])
    X=np.log1p(np.array([a[o-context:o] for o in origins])); Y=np.log1p(np.array([a[o:o+h] for o in origins]))
    boundary=n-24*28; tr=origins+h<=boundary; va=origins>=boundary
    if tr.sum()<30 or va.sum()<3: raise ValueError('Недостаточно окон MLP')
    xm=X[tr].mean(0); xs=X[tr].std(0); xs[xs<1e-8]=1
    ym=Y[tr].mean(0); ys=Y[tr].std(0); ys[ys<1e-8]=1
    Xt=(X[tr]-xm)/xs; Yt=(Y[tr]-ym)/ys; Xv=(X[va]-xm)/xs; Yv=(Y[va]-ym)/ys
    rng=np.random.default_rng(seed); dims=[context,32,h]
    W=[rng.normal(0,1/np.sqrt(dims[i]),(dims[i],dims[i+1])) for i in range(2)]
    B=[np.zeros(dims[i+1]) for i in range(2)]; params=[W[0],B[0],W[1],B[1]]
    m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
    def forward(x):
        hidden=np.tanh(x@W[0]+B[0]); return hidden,hidden@W[1]+B[1]
    best=np.inf; best_params=None; patience=0; history=[]
    for step in range(1,steps+1):
        ix=rng.integers(0,len(Xt),min(64,len(Xt))); xb=Xt[ix]; yb=Yt[ix]
        hidden,out=forward(xb); delta=2*(out-yb)/out.size
        g2=hidden.T@delta; b2=delta.sum(0); dh=(delta@W[1].T)*(1-hidden*hidden)
        grads=[xb.T@dh,dh.sum(0),g2,b2]
        for j,(p,g) in enumerate(zip(params,grads)):
            m[j]=.9*m[j]+.1*g; v[j]=.999*v[j]+.001*g*g
            p-=.0015*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        if step%20==0:
            vl=float(np.mean((forward(Xv)[1]-Yv)**2)); history.append((step,vl))
            if vl<best-1e-5: best=vl; best_params=[p.copy() for p in params]; patience=0
            else: patience+=1
            if patience>=5: break
    for p,saved in zip(params,best_params): p[...] = saved
    x=(np.log1p(a[-context:])-xm)/xs; output=forward(x[None,:])[1][0]*ys+ym
    return np.maximum(0,np.expm1(np.clip(output,0,np.log1p(2000)))),{'steps':step,'validation_mse_standardized':best,'train_windows':int(tr.sum()),'validation_windows':int(va.sum()),'history':history}
def forecast(train,mask,h=24):
    a=np.asarray(train,dtype=float); n=len(a)
    calendar=np.mean(np.stack([a[-168*k:-168*k+h] for k in range(1,9)]),axis=0)
    mlp,info=mlp_direct(a,mask,h); ridge,alphas=ridge_direct(a,mask,h); info['ridge_alphas']=alphas
    out={'Наивная':np.repeat(a[-1],h),'Суточная наивная':a[-24:].copy(),
         'Недельная наивная':a[-168:-168+h].copy(),'Календарное среднее':calendar,
         'Гармоническая регрессия':harmonic(a,h),'ARIMA(1,1,0)':arima_110(a,h),
         'Ridge direct':ridge,'MLP':mlp}
    assert all(len(v)==h and np.isfinite(v).all() for v in out.values())
    return out,info
def metrics(actual,pred):
    e=np.asarray(actual)-np.asarray(pred)
    return {'MAE':float(np.mean(np.abs(e))),'RMSE':float(np.sqrt(np.mean(e**2))),'Bias факт − прогноз':float(np.mean(e))}

