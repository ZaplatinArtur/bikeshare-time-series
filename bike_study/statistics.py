"""ACF, PACF and fixed-lag stationarity statistics."""
import numpy as np

def acf_values(v,max_lag):
    v=np.asarray(v,dtype=float); v=v-v.mean(); den=v@v
    return np.array([1. if lag==0 else float(v[lag:]@v[:-lag]/den) for lag in range(max_lag+1)])
def pacf_yw(v,max_lag):
    ac=acf_values(v,max_lag); result=[1.]
    for k in range(1,max_lag+1):
        mat=np.array([[ac[abs(i-j)] for j in range(k)] for i in range(k)])
        result.append(float(np.linalg.solve(mat+1e-10*np.eye(k),ac[1:k+1])[-1]))
    return np.array(result)


def adf_fixed(values,lags=7):
    v=np.asarray(values,dtype=float); diff=np.diff(v); t=np.arange(lags+1,len(v))
    X=np.column_stack([np.ones(len(t)),v[t-1]]+[diff[t-1-j] for j in range(1,lags+1)])
    target=diff[t-1]; coef=np.linalg.lstsq(X,target,rcond=None)[0]; e=target-X@coef
    var=(e@e)/(len(target)-X.shape[1]); se=np.sqrt(var*np.linalg.inv(X.T@X)[1,1])
    return float(coef[1]/se)
def kpss_level(values,lags=24):
    e=np.asarray(values,dtype=float); e=e-e.mean(); n=len(e); long_var=(e@e)/n
    for k in range(1,lags+1): long_var+=2*(1-k/(lags+1))*(e[k:]@e[:-k])/n
    return float(np.sum(np.cumsum(e)**2)/(n*n*long_var))

