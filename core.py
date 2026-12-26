import math, json, time, hashlib, random, os, gc, statistics, csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

VERSION='10.2'
SEQ=256
BATCH=40
STEP_TOKENS=SEQ*BATCH
VOCAB=16384
CONFIGS={
 'dense100':dict(d=768,h=1920,layers=14),
 'dense50':dict(d=512,h=1408,layers=14),
 'medium50':dict(d=640,h=1408,layers=10),
 'shallow50':dict(d=640,h=1920,layers=8),
 'shallow_wide50':dict(d=768,h=1920,layers=6),
 'moe1':dict(d=768,h=1920,layers=6,experts=4,topk=1),
 'moe2':dict(d=768,h=1920,layers=6,experts=4,topk=2),
}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**22),b''): h.update(b)
 return h.hexdigest()

def atomic_json(p,o):
 p=Path(p); q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); q.replace(p)

def atomic_save(p,o):
 p=Path(p); q=p.with_suffix(p.suffix+'.tmp'); torch.save(o,q); q.replace(p)

def load(p): return torch.load(p,map_location='cpu',weights_only=True)

class RMS(nn.Module):
 def __init__(self,d): super().__init__(); self.w=nn.Parameter(torch.ones(d))
 def forward(self,x): return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-5)).to(x.dtype)*self.w.to(x.dtype)

def rope(x,pos):
 inv=torch.exp(-math.log(10000)*torch.arange(0,x.size(-1),2,device=x.device,dtype=torch.float32)/x.size(-1))
 a=pos.float()[:,None]*inv[None,:]; c=a.cos().to(x.dtype); s=a.sin().to(x.dtype)
 u,v=x[...,::2],x[...,1::2]; return torch.stack((u*c-v*s,u*s+v*c),dim=-1).flatten(-2)

class Attention(nn.Module):
 def __init__(self,d):
  super().__init__(); self.n=d//64; self.k=self.n//2; self.q=nn.Linear(d,d,bias=False); self.kv=nn.Linear(d,self.k*128,bias=False); self.o=nn.Linear(d,d,bias=False)
 def forward(self,x,past=None,cache=False):
  b,t,d=x.shape; offset=0 if past is None else past[0].size(2)
  pos=torch.arange(offset,offset+t,device=x.device)
  q=rope(self.q(x).view(b,t,self.n,64).transpose(1,2),pos)
  k,v=self.kv(x).view(b,t,2,self.k,64).unbind(2); k=rope(k.transpose(1,2),pos); v=v.transpose(1,2)
  if past is not None: k=torch.cat((past[0],k),2); v=torch.cat((past[1],v),2)
  mask=None
  if past is not None and t>1: mask=torch.arange(k.size(2),device=x.device)[None,:]<=pos[:,None]
  y=F.scaled_dot_product_attention(q,k.repeat_interleave(2,dim=1),v.repeat_interleave(2,dim=1),attn_mask=mask,is_causal=(past is None and t>1))
  return self.o(y.transpose(1,2).reshape(b,t,d)),(k,v) if cache else None

class MLP(nn.Module):
 def __init__(self,d,h):
  super().__init__(); self.g=nn.Linear(d,h,bias=False); self.u=nn.Linear(d,h,bias=False); self.down=nn.Linear(h,d,bias=False)
 def forward(self,x): return self.down(F.silu(self.g(x))*self.u(x))

class MoE(nn.Module):
 def __init__(self,d,h,e,k,scale=1.):
  super().__init__(); assert h%e==0 and 1<=k<=e; self.e=e; self.k=k; self.scale=scale; self.router=nn.Linear(d,e,bias=False); self.experts=nn.ModuleList(MLP(d,h//e) for _ in range(e))
 def forward(self,x):
  z=x.reshape(-1,x.size(-1)); logits=self.router(z).float(); p=logits.softmax(-1); val,idx=p.topk(self.k,dim=-1)
  gate=val/val.sum(-1,keepdim=True) if self.k>1 else val/val.detach().clamp_min(1e-9)
  # Routing is sparse, but Python/nonzero introduces synchronization; no speed claim.
  out=torch.zeros_like(z); freq=F.one_hot(idx,self.e).float().mean((0,1)); aux=self.e*(freq*p.mean(0)).sum()+.001*logits.logsumexp(-1).square().mean()
  for i,expert in enumerate(self.experts):
   rows,slots=torch.where(idx==i)
   if rows.numel():
    v=expert(z.index_select(0,rows))*gate[rows,slots,None].to(z.dtype)*self.scale
    out=out.index_add(0,rows,v.to(out.dtype))
  return out.reshape_as(x),aux

class Block(nn.Module):
 def __init__(self,c):
  super().__init__(); d=c['d']; self.a=Attention(d); self.n1=RMS(d); self.n2=RMS(d); self.m=MoE(d,c['h'],c['experts'],c['topk'],c.get('expert_scale',1.)) if c.get('experts') else MLP(d,c['h'])
 def forward(self,x,past=None,cache=False):
  y,kv=self.a(self.n1(x),past,cache); x=x+y; z=self.n2(x)
  if isinstance(self.m,MoE): y,aux=self.m(z)
  else: y=self.m(z); aux=x.new_zeros((),dtype=torch.float32)
  return x+y,kv,aux

class Model(nn.Module):
 def __init__(self,c,vocab=VOCAB):
  super().__init__(); self.c=dict(c); self.vocab=vocab; self.emb=nn.Embedding(vocab,c['d']); self.blocks=nn.ModuleList(Block(c) for _ in range(c['layers'])); self.norm=RMS(c['d'])
  self.apply(self.init)
  for b in self.blocks:
   nn.init.normal_(b.a.o.weight,std=.02/math.sqrt(2*c['layers']))
   if isinstance(b.m,MLP): nn.init.normal_(b.m.down.weight,std=.02/math.sqrt(2*c['layers']))
   else:
    for ex in b.m.experts: nn.init.normal_(ex.down.weight,std=.02/math.sqrt(2*c['layers']))
 @staticmethod
 def init(m):
  if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,std=.02)
 def forward(self,x,past=None,cache=False,last=False):
  z=self.emb(x); kv=[]; aux=z.new_zeros((),dtype=torch.float32)
  for i,b in enumerate(self.blocks):
   z,k,a=b(z,None if past is None else past[i],cache); kv.append(k); aux=aux+a
  if last: z=z[:,-1:]
  return F.linear(self.norm(z),self.emb.weight),kv if cache else None,aux/len(self.blocks)

def counts(m):
 total=sum(p.numel() for p in m.parameters()); active=total
 for b in m.blocks:
  if isinstance(b.m,MoE): active-=(b.m.e-b.m.k)*sum(p.numel() for p in b.m.experts[0].parameters())
 return total,active

@torch.no_grad()
def upcycle(parent,k):
 c=dict(parent.c,experts=4,topk=k,expert_scale=4.); child=Model(c,parent.vocab)
 child.emb.load_state_dict(parent.emb.state_dict()); child.norm.load_state_dict(parent.norm.state_dict())
 for b,a in zip(child.blocks,parent.blocks):
  for n in ('a','n1','n2'): getattr(b,n).load_state_dict(getattr(a,n).state_dict())
  b.m.router.weight.zero_()
  for i,e in enumerate(b.m.experts):
   h=e.g.weight.size(0); sl=slice(i*h,(i+1)*h)
   e.g.weight.copy_(a.m.g.weight[sl]); e.u.weight.copy_(a.m.u.weight[sl]); e.down.weight.copy_(a.m.down.weight[:,sl])
 # Break router ties by small deterministic random perturbation only for actual sparse training.
 return child

class Corpus:
 def __init__(self,root):
  self.root=Path(root); self.m=json.loads((self.root/'MANIFEST.json').read_text(encoding='utf-8')); self.a={(s,k):np.memmap(self.root/f'{s}_{k}.bin',dtype='<u2',mode='r') for s in ('train','val','test') for k in ('web','wiki')}
  self.perm={}
  for key,a in self.a.items():
   n=(len(a)-1)//SEQ; mul=7919
   while math.gcd(n,mul)!=1: mul+=2
   self.perm[key]=(n,mul)
 def batch(self,step,offset=0,size=BATCH,split='train',device='cpu'):
  rows=[]
  for j in range(step*BATCH+offset,step*BATCH+offset+size):
   k='wiki' if j%5==4 else 'web'; rank=j//5 if k=='wiki' else j-j//5; n,mul=self.perm[split,k]
   if split=='train' and rank>=n: raise RuntimeError('Training corpus exhausted (no repeat)')
   i=((rank*mul+101)%n)*SEQ; rows.append(self.a[split,k][i:i+SEQ+1])
  a=torch.from_numpy(np.stack(rows).astype(np.int64)).to(device); return a[:,:-1],a[:,1:]

def locate_corpus(root='/kaggle/input'):
 paths=[]
 for p in Path(root).rglob('MANIFEST.json'):
  try:
   m=json.loads(p.read_text(encoding='utf-8'))
   if m.get('status')=='complete' and (p.parent/'train_web.bin').exists(): paths.append(p.parent)
  except (OSError,ValueError): pass
 if len(paths)!=1: raise RuntimeError(f'Attach exactly one complete CPU corpus; found {paths}')
 return paths[0]

@torch.no_grad()
def evaluate(m,corpus,split='val',batches=4,micro=5,device='cpu'):
 m.eval(); nll=correct=n=0
 for step in range(batches):
  for offset in range(0,BATCH,micro):
   x,y=corpus.batch(step,offset,min(micro,BATCH-offset),split,device); z=m(x)[0].float(); nll+=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item(); correct+=(z.argmax(-1)==y).sum().item(); n+=y.numel()
 return dict(nll=nll/n,ppl=math.exp(min(nll/n,50)),accuracy=correct/n,tokens=n)
