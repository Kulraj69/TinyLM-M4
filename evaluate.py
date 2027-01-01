"""Re-evaluate a saved model on held-out nonoverlapping chunks."""
import argparse, math, json
from pathlib import Path
import numpy as np
from train import Model, AdamW

def evaluate(folder):
    meta=json.loads((folder/'config.json').read_text())
    chars=meta['chars']; enc={c:i for i,c in enumerate(chars)}
    encode=lambda text:np.array([enc[c] for c in text])
    a=encode((folder/'train.txt').read_text()); b=encode((folder/'validation.txt').read_text())
    model=Model(len(chars),meta['d'],meta['context'],meta['heads'],meta['layers'])
    opt=AdamW(model.p);opt.load(folder/'checkpoint.npz',model)
    assert all(np.isfinite(v).all() for v in model.p.values())
    assert all(np.isfinite(v).all() for v in opt.m.values())
    assert all(np.isfinite(v).all() for v in opt.v.values())
    counts=np.ones((len(chars),len(chars)),dtype=np.float64)
    np.add.at(counts,(a[:-1],a[1:]),1); counts/=counts.sum(axis=1,keepdims=True)
    total=0; lm=0.; bigram=0.
    for p in range(0,len(b)-model.t,model.t*16):
        starts=np.arange(p,min(p+model.t*16,len(b)-model.t),model.t)[:,None]
        ids=starts+np.arange(model.t)
        lm+=model.loss(b[ids],b[ids+1])*ids.size
        bigram+=(-np.log(counts[b[ids],b[ids+1]])).sum()
        total+=ids.size
    rng=np.random.default_rng(7); x=rng.integers(0,len(chars),(2,model.t)); y=x.copy(); y[:,model.t//2:]=rng.integers(0,len(chars),(2,model.t//2))
    causal_err=float(np.max(abs(model.forward(x)[:,:model.t//2]-model.forward(y)[:,:model.t//2])))
    assert causal_err<1e-5
    results={'step':opt.step,'parameters':sum(v.size for v in model.p.values()),'eval_characters':total,'validation_loss':lm/total,'validation_perplexity':math.exp(lm/total),'bigram_loss':bigram/total,'bigram_perplexity':math.exp(bigram/total),'causality_max_error':causal_err,'checkpoint_finite':True}
    print(json.dumps(results,indent=2))
    (folder/'evaluation.json').write_text(json.dumps(results,indent=2)+'\n')
    samples={str(t):model.sample('The telescope ',chars,new=160,temperature=t) for t in [.2,.4,.6,.8]}
    (folder/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')
    # Portable logits fixture for a later MLX/PyTorch implementation.
    np.savez_compressed(folder/'parity_fixture.npz',input_ids=x,expected_logits=model.forward(x))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);evaluate(p.parse_args().folder)
