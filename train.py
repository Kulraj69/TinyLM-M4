#!/usr/bin/env python3
"""A tiny decoder-only Transformer, trained from scratch with NumPy."""
import argparse, json, time, csv, math, warnings
from pathlib import Path
import numpy as np
# Some Accelerate-backed NumPy builds raise spurious FP flags for finite matmuls.
# Check outputs and gradients explicitly; retain all other numerical warnings.
warnings.filterwarnings('ignore',message=r'(divide by zero|overflow|invalid value) encountered in matmul',category=RuntimeWarning)

def make_data():
    objects = ['moon','planet','comet','star','asteroid','nebula','galaxy','probe','satellite','telescope']
    actions = ['moves','shines','orbits','drifts','rotates','travels','glows','passes','appears','returns']
    locations = ['through the night','near the horizon','across the sky','beyond the clouds','in the distance','above the valley','near the sun','past the observer']
    templates = [
        'The {o} {a} {l}.\n',
        'At night, the observer watches the {o}. It {a} {l}.\n',
        'A scientist studies the {o} as it {a} {l}.\n',
        'Look at the {o}. It {a} {l}.\n',
        'The telescope tracks the {o} while it {a} {l}.\n',
    ]
    lines = [t.format(o=o,a=a,l=l) for t in templates for o in objects for a in actions for l in locations]
    rng = np.random.default_rng(41); rng.shuffle(lines)
    n = int(len(lines)*.9)
    return ''.join(lines[:n]), ''.join(lines[n:])

def softmax(x):
    z = np.exp(x - x.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

def ln(x):
    y = x-x.mean(axis=-1,keepdims=True)
    r = 1/np.sqrt((y*y).mean(axis=-1,keepdims=True)+1e-5)
    return y*r, r

def lnback(d,y,r):
    return r*(d-d.mean(axis=-1,keepdims=True)-y*(d*y).mean(axis=-1,keepdims=True))

class Model:
    def __init__(self,v,d=64,t=48,h=4,layers=2,seed=17):
        self.v,self.d,self.t,self.h,self.layers=v,d,t,h,layers
        rng=np.random.default_rng(seed)
        self.p={}
        def w(k,shape): self.p[k]=(rng.standard_normal(shape)*.02).astype(np.float32)
        w('token',(v,d)); w('position',(t,d)); w('out',(d,v))
        for i in range(layers):
            for k,shape in [('qkv',(d,3*d)),('proj',(d,d)),('up',(d,4*d)),('down',(4*d,d))]:
                w(f'{i}.{k}',shape)
    def forward(self,ids,cache=False):
        p=self.p; b,t=ids.shape; d=self.d; h=self.h; n=d//h
        x=p['token'][ids]+p['position'][:t]; cs=[]
        mask=np.triu(np.full((t,t),-np.inf,dtype=np.float32),1)
        for i in range(self.layers):
            prefix=f'{i}.'
            y,r=ln(x)
            q,k,v=np.split(y@p[prefix+'qkv'],3,axis=-1)
            q,k,v=[z.reshape(b,t,h,n).transpose(0,2,1,3) for z in (q,k,v)]
            a=softmax((q@k.swapaxes(-1,-2)) / math.sqrt(n)+mask)
            z=(a@v).transpose(0,2,1,3).reshape(b,t,d)
            x=x+z@p[prefix+'proj']
            y2,r2=ln(x); u=y2@p[prefix+'up']; f=np.maximum(u,0)
            x=x+f@p[prefix+'down']
            if cache: cs.append((y,r,q,k,v,a,z,y2,r2,u,f))
        y,r=ln(x); logits=y@p['out']; assert np.isfinite(logits).all(), 'nonfinite logits'
        return (logits,(ids,cs,y,r)) if cache else logits
    def loss(self,x,target,grad=False):
        if grad: logits,c=self.forward(x,True)
        else: logits=self.forward(x)
        b,t=x.shape; d=self.d; h=self.h; n=d//h; p=self.p
        pr=softmax(logits); bi=np.arange(b)[:,None]; ti=np.arange(t)[None,:]
        loss=float(-np.log(np.maximum(pr[bi,ti,target],1e-30)).mean())
        if not grad:return loss
        pr[bi,ti,target]-=1; dl=pr/(b*t)
        ids,cs,y,r=c; g={}
        def dot(a,b):return a.reshape(-1,a.shape[-1]).T@b.reshape(-1,b.shape[-1])
        g['out']=dot(y,dl); dx=lnback(dl@p['out'].T,y,r)
        for i in reversed(range(self.layers)):
            pre=f'{i}.'; y,r,q,k,v,a,z,y2,r2,u,f=cs[i]
            g[pre+'down']=dot(f,dx)
            du=(dx@p[pre+'down'].T)*(u>0)
            g[pre+'up']=dot(y2,du)
            dx=dx+lnback(du@p[pre+'up'].T,y2,r2)
            g[pre+'proj']=dot(z,dx)
            dz=(dx@p[pre+'proj'].T).reshape(b,t,h,n).transpose(0,2,1,3)
            da=dz@v.swapaxes(-1,-2); dv=a.swapaxes(-1,-2)@dz
            ds=a*(da-(da*a).sum(axis=-1,keepdims=True))/math.sqrt(n)
            dq=ds@k; dk=ds.swapaxes(-1,-2)@q
            dqkv=np.concatenate([w.transpose(0,2,1,3).reshape(b,t,d) for w in (dq,dk,dv)],axis=-1)
            g[pre+'qkv']=dot(y,dqkv)
            dx=dx+lnback(dqkv@p[pre+'qkv'].T,y,r)
        g['token']=np.zeros_like(p['token']); np.add.at(g['token'],ids,dx)
        g['position']=np.zeros_like(p['position']); g['position'][:t]=dx.sum(axis=0)
        assert all(np.isfinite(v).all() for v in g.values()), 'nonfinite gradient'
        return loss,g
    def sample(self,prompt,chars,new=180,temperature=.8,seed=111):
        rng=np.random.default_rng(seed); enc={c:i for i,c in enumerate(chars)}
        ids=[enc.get(c,enc.get(' ',0)) for c in prompt]
        for _ in range(new):
            prob=softmax(self.forward(np.array([ids[-self.t:]]))[0,-1]/temperature).astype(np.float64); prob/=prob.sum()
            ids.append(int(rng.choice(self.v,p=prob)))
        return ''.join(chars[i] for i in ids)

class AdamW:
    def __init__(self,p):
        self.m={k:np.zeros_like(v) for k,v in p.items()}; self.v={k:np.zeros_like(v) for k,v in p.items()}; self.step=0
    def update(self,p,g,lr):
        self.step+=1
        norm=math.sqrt(sum(float((v*v).sum()) for v in g.values())); scale=min(1,1/(norm+1e-8))
        for k,w in p.items():
            d=g[k]*scale; m=self.m[k]; v=self.v[k]
            m*=.9; m+=.1*d; v*=.999; v+=.001*d*d
            w-=lr*(m/(1-.9**self.step)/(np.sqrt(v/(1-.999**self.step))+1e-8)+.01*w)
    def save(self,path,model):
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**model.p,**{'adam_m.'+k:v for k,v in self.m.items()},**{'adam_v.'+k:v for k,v in self.v.items()},adam_step=np.array(self.step))
        tmp.replace(path)
    def load(self,path,model):
        with np.load(path) as f:
            for k in model.p:
                model.p[k][:]=f[k]; self.m[k][:]=f['adam_m.'+k]; self.v[k][:]=f['adam_v.'+k]
            self.step=int(f['adam_step'])

def batch(data,rng,b,t):
    pos=rng.integers(0,len(data)-t,size=b)[:,None]+np.arange(t)[None,:]
    return data[pos],data[pos+1]

def check_grad():
    m=Model(7,d=8,t=5,h=2,layers=2)
    rng=np.random.default_rng(1); x=rng.integers(0,7,(2,5)); y=rng.integers(0,7,(2,5))
    _,g=m.loss(x,y,True)
    for k in m.p:
        idx=np.unravel_index(np.argmax(abs(g[k])),g[k].shape); old=m.p[k][idx]; eps=.0005
        m.p[k][idx]=old+eps; a=m.loss(x,y); m.p[k][idx]=old-eps; b=m.loss(x,y); m.p[k][idx]=old
        num=(a-b)/(2*eps); ana=float(g[k][idx]); err=abs(num-ana)
        print(k,'analytic',round(ana,6),'numeric',round(num,6),'error',round(err,6))
        assert err<max(.003,.02*abs(ana)),k

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=1200); ap.add_argument('--lr',type=float,default=.0007); ap.add_argument('--out',default='run'); ap.add_argument('--batch',type=int,default=8); ap.add_argument('--eval-every',type=int,default=40); ap.add_argument('--resume',action='store_true'); ap.add_argument('--generate',default=None); ap.add_argument('--temperature',type=float,default=.6); ap.add_argument('--new',type=int,default=180); ap.add_argument('--check-grad',action='store_true'); args=ap.parse_args()
    if args.check_grad:check_grad();return
    if args.temperature<=0:ap.error('temperature must be positive')
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    train,val=make_data(); chars=sorted(set(train+val)); enc={c:i for i,c in enumerate(chars)}
    a=np.array([enc[c] for c in train]); b=np.array([enc[c] for c in val])
    model=Model(len(chars)); opt=AdamW(model.p)
    meta={'learning_rate':args.lr,'chars':chars,'d':model.d,'context':model.t,'heads':model.h,'layers':model.layers,'parameters':sum(w.size for w in model.p.values()),'train_chars':len(a),'val_chars':len(b),'dataset':'Original synthetic astronomy-themed sentences, distinct sentence split; template reuse','batch':args.batch,'backend':'NumPy CPU'}
    checkpoint=out/'checkpoint.npz'; metrics=out/'metrics.csv'
    if args.resume or args.generate is not None:opt.load(checkpoint,model)
    if args.resume and json.loads((out/'config.json').read_text())['batch']!=args.batch: raise ValueError('Resume with same batch size for token accounting')
    if args.generate is not None:print(model.sample(args.generate,chars,new=args.new,temperature=args.temperature));return
    (out/'config.json').write_text(json.dumps(meta,indent=2)+'\n')
    (out/'train.txt').write_text(train);(out/'validation.txt').write_text(val)
    print(json.dumps(meta),flush=True)
    start=opt.step; t0=time.perf_counter(); rng=np.random.default_rng(123+start)
    def evaluate(data,seed):
        r=np.random.default_rng(seed)
        return float(np.mean([model.loss(*batch(data,r,args.batch,model.t)) for _ in range(12)]))
    with metrics.open('a' if args.resume else 'w',newline='') as f:
        writer=csv.writer(f)
        if not args.resume:writer.writerow(['step','train_loss','validation_loss','validation_perplexity','tokens_seen','elapsed_s'])
        def report(step):
            tr,va=evaluate(a,5),evaluate(b,6); elapsed=time.perf_counter()-t0
            writer.writerow([step,tr,va,math.exp(va),step*args.batch*model.t,elapsed]);f.flush()
            opt.save(checkpoint,model)
            sample=model.sample('The telescope ',chars,new=140)
            (out/f'sample-{step}.txt').write_text(sample+'\n')
            print(f'step {step:4d} | train {tr:.4f} | val {va:.4f} | ppl {math.exp(va):.2f} | {elapsed:.1f}s',flush=True)
        if not args.resume:report(0)
        for s in range(start+1,start+args.steps+1):
            loss,g=model.loss(*batch(a,rng,args.batch,model.t),True)
            lr=args.lr*min(1,s/20)*(.25+.75*(1+math.cos(math.pi*(s-start)/args.steps))/2)
            opt.update(model.p,g,lr)
            if s%args.eval_every==0 or s==start+args.steps:report(s)
    print(model.sample('The telescope ',chars),flush=True)

if __name__=='__main__':main()
