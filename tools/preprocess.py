import numpy as np, re
def read_txt(path):
    rows=[]
    for line in open(path):
        toks=[t for t in re.split(r'[\s;,]+', line.strip()) if t]
        if toks: rows.append([float(t) for t in toks])
    A=np.array(rows,dtype=np.float64)
    A=A[:, ~np.all(np.isnan(A),0)]; A=A[~np.all(np.isnan(A),1)]
    if np.isnan(A).any(): A[np.isnan(A)]=np.nanmean(A)
    return A
def contrib(inl,outl):
    s=outl/inl; kw=2.0
    tri=lambda x:(1-np.abs(x))*(np.abs(x)<=1)
    h=(lambda x:s*tri(s*x)) if s<1 else tri
    if s<1: kw=kw/s
    x=np.arange(1,outl+1)[:,None]; u=x/s+0.5*(1-1/s)
    left=np.floor(u-kw/2); P=int(np.ceil(kw))+2
    idx=left+np.arange(P)[None,:]
    w=h(u-idx); w=w/w.sum(1,keepdims=True)
    aux=np.r_[np.arange(1,inl+1),np.arange(inl,0,-1)]
    idx=aux[(idx.astype(int)-1)%len(aux)]-1
    M=np.zeros((outl,inl))
    for i in range(outl):
        np.add.at(M[i],idx[i],w[i])
    return M
def resize(A,H,W):
    return contrib(A.shape[0],H)@A@contrib(A.shape[1],W).T
def preprocess(path,H=640,W=480):
    A=resize(read_txt(path),H,W).astype(np.float32)
    mn,mx=A.min(),A.max()
    return (A-mn)/(mx-mn) if mx>mn else np.zeros_like(A)
