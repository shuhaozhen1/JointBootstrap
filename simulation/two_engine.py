"""Cross-sample q=1,...,6 and maximum for Rademacher weights.

Ordered monomial symmetric sums in two_engine_fast.py compute subset moments.
At signs +/- only pairs of matching signs survive, with weights +/-2. For h
positive pairs and q-h negative pairs the deletion moments must be combined
before applying the inverse-variance polynomial. L=3 approximates LO; raw
uses the constant term only and undoes the numerical scaling featurewise.
The two maxima center the multipliers' inputs within groups. Only the second
LO maximum re-estimates the standard error from the signed residuals.
"""

import math
import re
from functools import lru_cache
import numpy as np

from cuda import Device


@lru_cache(None)
def _dev():
    return Device()


@lru_cache(None)
def _cuda(L, fp, Q=6):
    from two_engine_fast import monomial, pairing

    const = ",".join(str(math.comb(i, j)) + "." for i in range(7) for j in range(i + 1))
    s = f"""
#define L {L}
#define J {(L + 1) ** 2}
__device__ __constant__ double bc[28]={{{const}}};
__device__ __forceinline__ int ix(int a,int r){{return a*(a+1)/2+r;}}
__device__ __noinline__ void jets(double *e,const double *ps){{
{monomial(L, Q)}
}}
{pairing(L)}
"""
    s += r"""
__device__ __noinline__ void groupjet(const double *x, const signed char *s, int d, int n,
                     double *ep,double *em,double &s2,double &num){
  double p[7+2*L]={},m[7+2*L]={};
  #pragma unroll 1
  for(int i=0;i<n;i++){
     double u=x[i*d],z=1.; bool pos=s[i]>0;
     #pragma unroll
     for(int k=0;k<=6+2*L;k++){p[k]+=pos?z:0.;m[k]+=pos?0.:z;z*=u;}
  }
  s2=(p[2]+m[2])/(n-1.);
  num=(p[1]-m[1])/n;
  jets(ep,p);jets(em,m);
}
__device__ __noinline__ void shiftx(double *p,double *m,double delta){
  // E_r(x + delta) on the selected a observations. Deletion moments use centered x.
  #pragma unroll 1
  for(int a=1;a<=6;a++)for(int r=a;r>0;r--){
    double z=1.;
    for(int k=r-1;k>=0;k--){
       z*=delta; double c=z*bc[ix(a-k,r-k)];
       #pragma unroll
       for(int j=0;j<J;j++){
          p[J*ix(a,r)+j]+=c*p[J*ix(a,k)+j];
          m[J*ix(a,r)+j]+=c*m[J*ix(a,k)+j];
       }
    }
  }
}
extern "C" __global__ void study(const double* x,const double* y,const double* delta,const double* scale,
       const signed char* s,const int* shape,const double *norm,double *out){
 int j=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y;
 int n=shape[0],m=shape[1],d=shape[2];
 if(j>=d)return;
 s+=b*(n+m);
 double ep[28*J],em[28*J],fp[28*J],fm[28*J],sx,sy,nx,ny,vs=double(n)*m/(n+m);
 groupjet(x+j,s,d,n,ep,em,sx,nx);groupjet(y+j,s+n,d,m,fp,fm,sy,ny);
 shiftx(ep,em,delta[j]);
 double z[15]={};
 z[13]=sqrt(vs)*fabs(b?nx-ny:delta[j]);
 z[12]=z[13]*scale[j];
 double wv=1.-vs*(nx*nx/(n-1)+ny*ny/(m-1));
 z[14]=b ? (wv>0. ? z[13]/sqrt(wv) : 0.) : z[13];
 double pos[7*K],neg[7*K];
 combine(ep,fp,pos);combine(em,fm,neg);
 finalsum(pos,neg,sx,sy,n,m,vs,b,norm,scale[j],z);
 #pragma unroll
 for(int u=0;u<15;u++){
    double a=z[u];
    #pragma unroll
    for(int k=16;k;k>>=1){
       double t=__shfl_down_sync(0xffffffff,a,k);a=u>=12?fmax(a,t):a+t;
    }
    if(threadIdx.x%32==0)out[(b*(d/32)+j/32)*15+u]=a;
 }
}
"""
    if Q != 6:
        assert Q in (2, 4)
        slots = (Q + 1) * (Q + 2) // 2
        s = s.replace("<=6;", f"<={Q};").replace("<=6+2*L", f"<={Q}+2*L")
        s = (
            s.replace("[28*J]", f"[{slots}*J]")
            .replace("[7*K]", f"[{Q + 1}*K]")
            .replace("[7+2*L]", f"[{Q + 1}+2*L]")
        )
    if fp:
        s = s.replace("double", "float")
        s = re.sub(r"(?<![\w.])(\d+\.\d*(e[-+]\d+)?)", r"\1f", s)
    return s


def _summands(X, Y, sx, sy, L, fp, Q=6):
    if L not in range(6):
        raise ValueError("Expected a variance expansion degree from 0 to 5")
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    n, m, d = len(X), len(Y), X.shape[1]
    if n < 8 or m < 8 or Y.shape[1] != d or d == 0 or sx.shape != (len(sy), n) or sy.shape[1] != m:
        raise ValueError("invalid data or sign dimensions")
    signs = np.vstack([np.ones(n + m, dtype=np.int8), np.hstack([sx, sy])])
    if not (abs(signs) == 1).all():
        raise ValueError("Rademacher signs required")
    signs = np.ascontiguousarray(signs, np.int8)
    ne = n * m / (n + m)
    norm = [
        ne ** (0.5 * q) * math.factorial(q) ** 1.5 / math.perm(n, q) / math.perm(m, q)
        for q in range(7)
    ]
    mx, my = X.mean(0), Y.mean(0)
    scale = np.sqrt(ne * (X.var(0, ddof=1) / n + Y.var(0, ddof=1) / m))
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("continuous positive variances required")
    pad = (-d) % 32
    # For tiny samples the high-order inclusion-exclusion sums need extra precision.
    fp = fp and min(n, m) >= 24
    dtype = np.float32 if fp else np.float64

    def prep(a):
        if pad:
            a = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, pad)])
        return np.ascontiguousarray(a, dtype)

    # Padded features are identically zero in all four inputs.
    inputs = [prep(t) for t in ((X - mx) / scale, (Y - my) / scale, (mx - my) / scale, scale)]
    inputs.extend([signs, np.array([n, m, d + pad], np.int32), np.array(norm, dtype)])
    buf = np.empty((len(signs), (d + pad) // 32, 15), dtype)
    g = _dev()
    g.run(g.kernel(_cuda(L, fp, Q)), ((d + pad + 63) // 64, len(signs), 1), (64, 1, 1), inputs, buf)
    return buf


def _reduce(a):
    return np.column_stack((a[:, :, :12].sum(1, dtype=np.float64), a[:, :, 12:].max(1)))


def _pack(a):
    if not np.isfinite(a).all():
        raise FloatingPointError("nonfinite cross scores")
    return (
        a[:, [0, 1, 2, 3, 4, 5, 12]],
        a[:, [6, 7, 8, 9, 10, 11, 13]],
        a[:, [6, 7, 8, 9, 10, 11, 14]],
    )


def scores(X, Y, sx, sy, L=3, fp=True):
    """Return raw, fixed LO, renewed LO, each (B+1,7), with signed odd orders."""
    return _pack(_reduce(_summands(X, Y, sx, sy, L, fp)))


def shift_scores(X, Y, sx, sy, shifts, L=3, fp=True):
    """One tuple per additive X shift; reuse all unchanged features."""
    shifts = np.asarray(shifts, float)
    if shifts.ndim != 2 or shifts.shape[1] != X.shape[1]:
        raise ValueError("expected shifts of shape (m,d)")
    fix = np.all(shifts == 0, axis=0)
    if not fix.any():
        return [scores(X + h, Y, sx, sy, L, fp) for h in shifts]
    base = _reduce(_summands(X[:, fix], Y[:, fix], sx, sy, L, fp))
    if fix.all():
        return [_pack(base) for h in shifts]
    x, y = X[:, ~fix], Y[:, ~fix]
    out = []
    for h in shifts[:, ~fix]:
        v = _reduce(_summands(x + h, y, sx, sy, L, fp))
        v[:, :12] += base[:, :12]
        v[:, 12:] = np.maximum(v[:, 12:], base[:, 12:])
        out.append(_pack(v))
    return out
