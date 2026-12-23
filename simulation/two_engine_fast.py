"""Code generators for the two-sample Rademacher test.

M_lambda = sum over ordered distinct indices of x1^lambda1 ... xk^lambdak.
Multiplication by a power sum p_l appends l or increases one existing exponent.
Sum e_r(x_I) (sum_I x)^p (sum_I x^2)^h over all subsets I of size a
by expanding first into M_lambda and completing the unused a-len(lambda) slots.
"""

from collections import Counter
from math import factorial, comb
from functools import lru_cache
from itertools import product


def _step(key, k):
    for j in range(len(key)):
        yield tuple(sorted(key[:j] + (key[j] + k,) + key[j + 1 :]))


def _expand(r, p, h):
    z = {(1,) * r: 1}
    for k in [1] * p + [2] * h:
        y = Counter()
        for key, c in z.items():
            if len(key) < 6:
                y[tuple(sorted(key + (k,)))] += c
            for new in _step(key, k):
                y[new] += c
        z = y
    return z


@lru_cache(None)
def monomial(L, Q=6):
    pairs = [(p, h) for h in range(L + 1) for p in range(2 * (L - h) + 1)]
    terms = []
    seen = {(): "1."}

    def emit(c):
        if c == 1:
            return ""
        return f"{c}.*"

    def get(key):
        if key not in seen:
            l, tail = key[0], key[1:]
            expr = f"ps[{l}]"
            if tail:
                expr += "*" + get(tail)
            for t, c in Counter(_step(tail, l)).items():
                expr += "-" + emit(c) + get(t)
            v = f"m{len(seen)}"
            terms.append(f"double {v}={expr};")
            seen[key] = v
        return seen[key]

    for a in range(1, Q + 1):
        for r in range(a):
            prev = f"c{a - 1}_{r}" if a > r + 1 else "1."
            terms.append(f"double c{a}_{r}= {prev}*(ps[0]-{a - 1}.)*(1./{a - r}.);")
    for r in range(Q + 1):
        for z, (p, h) in enumerate(pairs):
            keys = _expand(r, p, h)
            allterms = {}
            for t, c in keys.items():
                allterms.setdefault(len(t), []).append(emit(c) + get(t))
            bylen = {}
            for k, parts in allterms.items():
                if len(parts) == 1:
                    bylen[k] = parts[0]
                else:
                    name = f"s{r}_{z}_{k}"
                    terms.append("double " + name + "=" + "+".join(parts) + ";")
                    bylen[k] = name
            for a in range(r, Q + 1):
                expr = "+".join(
                    (f"c{a}_{k}*" if a > k else "") + t for k, t in bylen.items() if k <= a
                )
                if expr:
                    if r >= 2:
                        expr = f"(1./{factorial(r)}.)*({expr})"
                    if a:
                        expr = f"ps[0]>={a}.?{expr}:0."
                else:
                    expr = "0."
                terms.append(f"e[{(a * (a + 1) // 2 + r) * len(pairs) + z}]={expr};")
    return "\n".join(terms)


@lru_cache(None)
def pairing(L):
    # (Ax^p Wx^h, Ay^r Wy^k) for selected sums A and sums of squares W.
    pts = [(p, h) for h in range(L + 1) for p in range(2 * (L - h) + 1)]
    ids = {key: i for i, key in enumerate(pts)}
    pairs = [
        u + v for u in pts for v in pts if (u[0] + 1) // 2 + u[1] + (v[0] + 1) // 2 + v[1] <= L
    ]
    ii = {key: i for i, key in enumerate(pairs)}
    even = [key for key in pairs if key[0] % 2 == 0 and key[2] % 2 == 0]
    F = "\n".join(f"w[{j}]+=c*x[{ids[t[:2]]}]*y[{ids[t[2:]]}];" for t, j in ii.items())
    combine = []
    extract = []
    for z, key in enumerate(even):
        parts = []
        for u in product(*(range(k + 1) for k in key)):
            c = 1
            for k, i in zip(key, u, strict=True):
                c *= comb(k, i)
            v = tuple(k - i for k, i in zip(key, u, strict=True))
            parts.append(("" if c == 1 else f"{c}.*") + f"a[{ii[u]}]*b[{ii[v]}]")
        combine.append(f"t[{z}]+=factor*(" + "+".join(parts) + ");")
        exp = (key[0] // 2, key[1], key[2] // 2, key[3])
        coef = factorial(sum(exp))
        for k in exp:
            coef //= factorial(k)
        term = f"c[{sum(exp)}]*t[{z}]"
        if coef != 1:
            term += f"*{coef}."
        for v, k in zip(["bx", "ax", "by", "ay"], exp, strict=True):
            term += ("*" + v) * k
        extract.append(f"dst+={term};")
    funcs = r"""
#define K __K__
#define NTERM __NT__
__device__ __noinline__ void combine(const double *u,const double *v,double *out){
 #pragma unroll 1
 for(int h=0;h<=6;h++) {
   double w[K]={};
   #pragma unroll 1
   for(int r=0;r<=h;r++){
     const double* x=u+J*ix(h,r), *y=v+J*ix(h,h-r);
     double c=((h-r)&1?-1.:1.)/bc[ix(h,r)];
     __F__
   }
   #pragma unroll
   for(int j=0;j<K;j++)out[h*K+j]=w[j];
 }
}
__device__ __noinline__ void finalsum(const double *u,const double *v, double sx, double sy,
               int n,int m,double vs,int draw,const double* norm,double sc,double *z){
 double undo=1.;
 #pragma unroll 1
 for(int q=1;q<=6;q++){
   double t[NTERM]={};
   #pragma unroll 1
   for(int h=0;h<=q;h++){
     int l=q-h;
     const double *a=u+K*h, *b=v+K*l;
     double factor=(l&1?-1.:1.)/bc[ix(q,h)];
     __COMBINE__
   }
   double ax=-vs/n/(n-q-1), ay=-vs/m/(m-q-1);
   double bx=ax/(n-q), by=ay/(m-q), lambda=-q*(ax*sx+ay*sy);
   double c[L+1]={1.}, coeff=1.;
   #pragma unroll
   for(int i=1;i<=L;i++){
     coeff*=-(.5*q+i-1)/i;
     double v=coeff;
     #pragma unroll
     for(int j=i;j>=0;j--){
       c[j]+=v*bc[ix(i,j)];v*=lambda;
     }
   }
   double dst=0.;
   __EXTRACT__
   double a=norm[q]*(draw?(1<<q):1);
   undo*=sc;
   z[q-1]=a*t[0]*undo; z[q+5]=a*dst;
 }
}
"""
    funcs = funcs.replace("__K__", str(len(pairs))).replace("__NT__", str(len(even)))
    return (
        funcs.replace("__F__", F)
        .replace("__COMBINE__", "\n".join(combine))
        .replace("__EXTRACT__", "\n".join(extract))
    )
