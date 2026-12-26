import struct, math
WEIGHT_SHA='3ce7af34ff3b185a6f24cbdcb37fa676c403a3731451253d986cee20d055fcc9'
LAYERS=(2,6,9,11)
def expand(counts):
    return [0,0]+[k for k,w in zip(counts,(4,3,2,21)) for _ in range(w)]
def counts(prop,n):
    assert len(prop)==4 and 0<=n<=130
    ks=[]
    for r in prop:
        assert math.isfinite(r) and 0<=r<=1.00001
        k=int(struct.unpack("f",struct.pack("f",r*n))[0])
        ks.append(min(n,max(k,1,ks[-1] if ks else 0)))
    return ks
def zone(q):return (q-1)//64*4+(q-1)%16//4
