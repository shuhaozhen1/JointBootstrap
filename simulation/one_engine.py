"""One-sample raw and leave-out scores, observations followed by bootstrap draws.

The multipliers are shared across columns. Odd scores are signed. Apply the
absolute value only at the calibration step. X must already be null-adjusted.
"""

import math
from cuda import Device
from functools import lru_cache
import numpy as np


@lru_cache(None)
def _device():
    return Device()


_base = r"""
__device__ __forceinline__ void update(real *e,real z){
    #pragma unroll
    for(int i=Q;i>=1;--i)e[i]+=e[i-1]*z;
}
// Each block owns one bootstrap row and a collection of disjoint 128-column
// strips. Reduce within each warp, then reduce the four warp outputs.
__device__ __forceinline__ void reduce(real *acc,double *out){
    __shared__ double v[WIDTH][4];
    int t=threadIdx.x;
    #pragma unroll
    for(int k=0;k<WIDTH;k++){
        double a=acc[k];
        #pragma unroll
        for(int h=16;h;h>>=1){
            double b=__shfl_down_sync(0xffffffff,a,h);
            a=(k%(Q+1)==Q)?fmax(a,b):a+b;
        }
        if(!(t&31))v[k][t>>5]=a;
    }
    __syncthreads();
    if(t<WIDTH){
        double *u=v[t];
        out[(blockIdx.x*gridDim.y+blockIdx.y)*WIDTH+t]=
            (t%(Q+1)==Q)?fmax(fmax(u[0],u[1]),fmax(u[2],u[3])):(u[0]+u[1])+(u[2]+u[3]);
    }
}
"""

_plain = r"""
extern "C" __global__ void study(const real* data,const real* signs,const int *shape,double* out){
    int n=shape[0],d=shape[1],b=blockIdx.x;
    const real *s=signs+b*n;
    real a[WIDTH]={};
    for(int j=128*blockIdx.y+threadIdx.x;j<d;j+=128*gridDim.y){
        real e[Q+1]={1};
        #pragma unroll 8
        for(int i=0;i<n;i++)update(e,s[i]*data[i*d+j]);
        #pragma unroll
        for(int k=0;k<Q;k++)a[k]+=e[k+1];
        a[Q]=fmax(a[Q],fabs(e[1]));
    }
    reduce(a,out);
}
"""

# In the Gamma integral set t=z^2, yielding the factor 2 z^(q-1) dz.
# The split at the Q-th largest squared entry keeps all exponential arguments
# nonpositive, even for the highly concentrated columns in model 1C.
_leave = r"""
__device__ __forceinline__ real expo(real x){
    if constexpr(sizeof(real)==4)return __expf(x);
    else return exp(x);
}
extern "C" __global__ void study(const real* data,const real* signs,const int *shape,
                                 const real* nodes,double* out){
    int n=shape[0],d=shape[1],b=blockIdx.x,L=shape[2];
    const real *s=signs+b*n;
    real a[WIDTH]={};
    for(int j=128*blockIdx.y+threadIdx.x;j<d;j+=128*gridDim.y){
        real e[Q+1]={1},top[Q]={},ss=0;
        int nonzero=0;
        #pragma unroll 2
        for(int i=0;i<n;i++){
            real w=data[i*d+j],v=w*s[i];
            update(e,v);
            ss+=w*w;
            nonzero+=(w!=0);
            #pragma unroll
            for(int k=0;k<Q;k++){
                real t=top[k];
                bool swap=fabs(w)>fabs(t);
                top[k]=swap?w:t;
                w=swap?t:w;
            }
        }
        #pragma unroll
        for(int k=0;k<Q;k++)a[k]+=e[k+1];
        a[Q]=fmax(a[Q],fabs(e[1]));
        if(nonzero==0)continue;
        real c=1/sqrt(ss);
        a[2*Q+1]=fmax(a[2*Q+1],fabs(e[1])*c);
        if(nonzero==1)continue;
        real threshold=fabs(top[Q-1]);
        // Find signed values at the large observations. Equal magnitudes
        // strictly above the threshold have to be allocated once each.
        real signedtop[Q]={};
        int pos=0;
        #pragma unroll 2
        for(int i=0;i<n;i++){
            real w=data[i*d+j];
            if(fabs(w)>threshold){
                real v=s[i]*w*c,r=fabs(w);
                bool found=false;
                #pragma unroll
                for(int k=0;k<Q;k++){
                    if(!found && r==fabs(top[k]) && !(pos&(1<<k))){
                        signedtop[k]=v;
                        pos|=(1<<k);
                        found=true;
                    }
                }
            }
        }
        real v[Q],rem[Q+1]={1};
        real beta=1;
        #pragma unroll
        for(int k=0;k<Q;k++){
            real z=top[k]*c;
            v[k]=z*z;
            rem[k+1]=rem[k]-v[k];
            if(k+1<nonzero)beta=rem[k+1];
        }
        if(beta<=0){a[Q+1]+=0./0.;continue;}
        // Rational map of Legendre nodes on [0,1] to [0,sqrt(T/beta)].
        real end=sqrt(nodes[2*L]/beta),r=end*((real)0.23);
        #pragma unroll 1
        for(int h=0;h<L;h++){
            real y=nodes[2*h],den=r+(1-r)*y;
            real z=end*y/den, t=z*z,w=nodes[2*h+1]*r*end/(den*den);
            real core[Q+1]={1};
            #pragma unroll 4
            for(int i=0;i<n;i++){
                real x=data[i*d+j];
                real u=(fabs(x)>threshold)?0:x*c;
                update(core,s[i]*u*expo(t*(u*u-v[Q-1])));
            }
            real high[Q+1]={1};
            #pragma unroll
            for(int k=0;k<Q-1;k++){
                #pragma unroll
                for(int l=k+1;l>0;--l)
                    high[l]+=signedtop[k]*high[l-1]*expo(t*(v[k]-v[l-1]));
            }
            #pragma unroll
            for(int k=1;k<=Q;k++){
                real x=0;
                #pragma unroll
                for(int l=0;l<=k;l++){
                    x+=high[l]*core[k-l]*expo(-t*(rem[l]-(k-l)*v[Q-1]));
                }
                if(k<nonzero)a[Q+k]+=w*x;
                w*=z;
            }
        }
    }
    reduce(a,out);
}
"""


@lru_cache(None)
def _norm(n, q):
    return np.array([1 / math.sqrt(math.comb(n, i)) for i in range(1, q + 1)] + [1 / math.sqrt(n)])


@lru_cache(None)
def _nodes(l, precision):
    # L=3 is the common API default.  It specifies the two-sample Taylor
    # degree elsewhere; here it requests the 24-node Gamma rule.
    k = {3: 24, 5: 40}.get(l, l)
    if k < 8:
        raise ValueError("specify at least 8 integration nodes")
    z, w = np.polynomial.legendre.leggauss(k)
    return np.r_[np.column_stack(((z + 1) / 2, w)).ravel(), 22 if k < 32 else 38].astype(
        "f" if precision == "float" else "d"
    )


@lru_cache(None)
def _lonorm(n, q):
    return np.array(
        [
            (n - i) ** (0.5 * i) / math.gamma(0.5 * i) / math.sqrt(math.comb(n, i))
            for i in range(1, q + 1)
        ]
        + [1.0]
    )


def _lo_scores(X, signs, q, L, precision):
    n, d = X.shape
    b = len(signs)
    if q > 6:
        raise ValueError("LO supports up to order 6")
    nodes = _nodes(192 if n < 24 and L == 3 else L, precision)
    x = np.ascontiguousarray(X, dtype=nodes.dtype)
    s = np.empty((b + 1, n), dtype=x.dtype)
    s[0] = 1
    s[1:] = signs
    tiles = min(16, (d + 127) // 128)
    o = np.empty((b + 1, tiles, 2, q + 1))
    _device().run(
        _kernel(q, precision, True),
        (b + 1, tiles, 1),
        (128, 1, 1),
        [x, s, np.array([n, d, len(nodes) // 2], np.int32), nodes],
        o,
    )
    result = o.sum(axis=1)
    result[:, :, -1] = o[:, :, :, -1].max(axis=1)
    result[:, 0] *= _norm(n, q)
    result[:, 1] *= _lonorm(n, q)
    if not np.isfinite(result).all():
        raise FloatingPointError("one sample LO nonfinite")
    return result[:, 0].copy(), result[:, 1].copy()


@lru_cache(None)
def _kernel(q, precision, mode):
    width = (q + 1) * (2 if mode else 1)
    prefix = f"#define Q {q}\n#define WIDTH {width}\nusing real = {precision};\n"
    return _device().kernel(prefix + _base + (_plain if not mode else _leave))


def scores(X, signs, q=6, L=3, lo=True, *, precision=None):
    """Return (raw,LO) arrays of shape (B+1,q+1), or (raw,None) for lo=False."""
    n, d = X.shape
    b = signs.shape[0]
    if not (0 < q <= 8 and q < n and d > 0 and signs.shape == (b, n)):
        raise ValueError("invalid order, sample dimensions or multipliers")
    if not np.isin(signs, [-1, 1]).all():
        raise ValueError("Rademacher signs required")
    if precision is None:
        precision = "double" if n < 24 else "float"
    if precision not in ("float", "double"):
        raise ValueError(precision)
    if lo:
        return _lo_scores(X, signs, q, L, precision)
    x = np.ascontiguousarray(X, dtype=precision if precision == "double" else np.float32)
    s = np.empty((b + 1, n), dtype=x.dtype)
    s[0] = 1
    s[1:] = signs
    tiles = min(16, (d + 127) // 128)
    o = np.empty((b + 1, tiles, q + 1))
    _device().run(
        _kernel(q, precision, False),
        (b + 1, tiles, 1),
        (128, 1, 1),
        [x, s, np.array([n, d], np.int32)],
        o,
    )
    result = o.sum(axis=1)
    result[:, -1] = o[:, :, -1].max(axis=1)
    result *= _norm(n, q)
    if not np.isfinite(result).all():
        raise FloatingPointError("raw score overflow")
    return result, None


def combine(a, b):
    """Combine scores computed on disjoint feature blocks with identical draws."""
    z = a + b
    z[:, -1] = np.maximum(a[:, -1], b[:, -1])
    return z
