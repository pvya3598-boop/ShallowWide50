from core import *
import shutil

# All models receive the same prefix of one deterministic corpus permutation.
# Stage targets are rounded DOWN to complete optimizer steps.
STAGES=[('screen',5_000_000),('compare',20_000_000),('upcycle',25_000_000),('long',100_000_000),('long',200_000_000),('long',400_000_000)]
BASE=['dense100','dense50','medium50','shallow50','shallow_wide50','moe1','moe2']
SHALLOW=['medium50','shallow50','shallow_wide50']
SEED=101

def new_model(c,seed=SEED):
 torch.manual_seed(seed); return Model(c)

def optimizer(m,device):
 return torch.optim.AdamW(m.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.1,fused=(device=='cuda'))

def scaler_for(device): return torch.amp.GradScaler('cuda',enabled=(device=='cuda'),init_scale=1024)

def lr_at(step):
 # Same fixed horizon for all candidates; no restart at promotion.
 warm=max(1,1_000_000//STEP_TOKENS); end=400_000_000//STEP_TOKENS
 return 3e-4*min(1,(step+1)/warm)*(.1+.9*(1+math.cos(math.pi*min(1,step/end)))/2)

def train_step(m,opt,scaler,corpus,step,micro,device):
 m.train(); opt.zero_grad(set_to_none=True); accum=0.
 for g in opt.param_groups:g['lr']=lr_at(step)
 for off in range(0,BATCH,micro):
  n=min(micro,BATCH-off); x,y=corpus.batch(step,off,n,device=device)
  with torch.autocast(device_type=device,dtype=torch.float16,enabled=(device=='cuda')):
   z,_,aux=m(x); ce=F.cross_entropy(z.flatten(0,1),y.flatten()); loss=(ce+.01*aux)*(n/BATCH)
  scaler.scale(loss).backward(); accum+=float(ce.detach())*n/BATCH
 scaler.unscale_(opt); norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); before=scaler.get_scale(); scaler.step(opt); scaler.update(); skip=scaler.get_scale()<before
 if not math.isfinite(accum): raise RuntimeError('Nonfinite training loss; stop and inspect checkpoint')
 if device=='cpu' and not torch.isfinite(norm): raise RuntimeError('Nonfinite gradient')
 return accum,skip

def tune_micro(corpus_dir,candidates=(5,10,20)):
 corpus=Corpus(corpus_dir); results=[]
 for micro in candidates:
  m=opt=sc=None
  try:
   m=new_model(CONFIGS['dense100']).cuda();opt=optimizer(m,'cuda');sc=scaler_for('cuda')
   train_step(m,opt,sc,corpus,0,micro,'cuda');torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
   train_step(m,opt,sc,corpus,1,micro,'cuda');torch.cuda.synchronize()
   results.append(dict(micro=micro,tok_s=STEP_TOKENS/(time.perf_counter()-start),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
  except torch.cuda.OutOfMemoryError: print('OOM micro',micro,flush=True)
  finally:
   del m,opt,sc;gc.collect();torch.cuda.empty_cache()
 if not results: raise RuntimeError('No microbatch fit; try MICRO_BATCH=2')
 best=max(results,key=lambda r:r['tok_s'])['micro'];print('MICROBATCH',results,'chosen',best,flush=True);return best,results

def state_file(out,name): return out/f'{name}.pt'

def init_state(out,name,c=None,parent=None,topk=None):
 if parent is None:
  m=new_model(c); step=0; lineage=None
 else:
  pp=load(state_file(out,parent)); m=Model(pp['config']); m.load_state_dict(pp['model']); step=pp['step']; lineage=parent
  if topk:
   dense=m; m=upcycle(dense,topk)
   # With all experts, uniform routing reconstructs the original dense MLP.
   probe=torch.randint(0,VOCAB,(1,16)); m.eval(); dense.eval()
   with torch.no_grad():
    for b in m.blocks:b.m.k=4
    err=(m(probe)[0]-dense(probe)[0]).abs().max().item()
    if err>1e-4: raise RuntimeError(f'Upcycling identity failed: {err}')
    for b in m.blocks:
     b.m.k=topk; torch.nn.init.normal_(b.m.router.weight,std=.001)
   print('Upcycle all-expert logit max error',err,flush=True)
   del dense
  del pp
 opt=optimizer(m,'cpu'); sc=scaler_for('cpu')
 atomic_save(state_file(out,name),dict(version=VERSION,name=name,config=m.c,model=m.state_dict(),optimizer=opt.state_dict(),scaler=None,step=step,skipped=0,train_seconds=0.,seed=SEED,parent=lineage,start_step=step,history=[]))
 del m,opt,sc; gc.collect()

def restore(out,name,device):
 p=load(state_file(out,name)); m=Model(p['config']); m.load_state_dict(p['model']); m.to(device); opt=optimizer(m,device)
 opt.load_state_dict(p.pop('optimizer'))
 # Restored param groups from initial CPU state contain fused=False; enforce actual device.
 for g in opt.param_groups:g['fused']=(device=='cuda')
 sc=scaler_for(device)
 if p.get('scaler') and device=='cuda':sc.load_state_dict(p['scaler'])
 p.pop('model'); p.pop('scaler'); return m,opt,sc,p

def checkpoint(out,p,m,opt,sc):
 atomic_save(state_file(out,p['name']),dict(p,model=m.state_dict(),optimizer=opt.state_dict(),scaler=sc.state_dict()))

def report(out,run): atomic_json(out/'RUN_STATE.json',run); atomic_json(out/'SEND_TO_CHATGPT_R10_TRAIN.json',run)

def find_previous(root):
 candidates=[]
 for p in Path(root).rglob('RUN_STATE.json'):
  if p.parent.name=='r10_run':candidates.append(p.parent)
 if len(candidates)>1:raise RuntimeError('Attach ONLY the latest saved TRAIN output (not all earlier versions).')
 return candidates[0] if candidates else None

def run_training(corpus_dir,out,session_hours=7.5,total_hours=26.0,micro=5,previous=None,started=None,device='cuda'):
 started=time.monotonic() if started is None else started; out=Path(out); out.mkdir(parents=True,exist_ok=True)
 if micro not in (2,4,5,8,10,20,40):raise ValueError('micro must divide 40')
 if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Select GPU in Kaggle Settings')
 if device=='cuda':print('GPU:',torch.cuda.get_device_name(0),'count:',torch.cuda.device_count(),'(one GPU used)',flush=True)
 corpus=Corpus(corpus_dir); signature=sha(Path(corpus_dir)/'MANIFEST.json')
 if previous is not None and not (out/'RUN_STATE.json').exists():
  previous=Path(previous); old=json.loads((previous/'RUN_STATE.json').read_text(encoding='utf-8'))
  if old['corpus_sha256']!=signature or old['version']!=VERSION:raise RuntimeError('Incompatible resume')
  for n in old['models']:
   src=state_file(previous,n); expected=old['models'][n]['sha256']
   if sha(src)!=expected:raise RuntimeError(f'Corrupt checkpoint: {n}')
   shutil.copyfile(src,state_file(out,n))
  shutil.copyfile(previous/'RUN_STATE.json',out/'RUN_STATE.json')
 if (out/'RUN_STATE.json').exists():
  run=json.loads((out/'RUN_STATE.json').read_text(encoding='utf-8'))
  if run['corpus_sha256']!=signature or run['version']!=VERSION:raise RuntimeError('Incompatible local state')
 else:
  run=dict(version=VERSION,corpus_sha256=signature,models={},stage=0,spent_seconds=0.,sessions=0,status='new',history=[],promoted=[],seed=SEED,configurations=CONFIGS,step_tokens=STEP_TOKENS,notes=['Single GPU; FP16 AMP with FP32 master parameters','Budget includes local session wall time, not Kaggle queue/boot time','One seed; 400M not guaranteed','No test-set selection'])
 base_spent=run['spent_seconds']; run['sessions']+=1
 deadline=started+max(0,min(session_hours*3600,total_hours*3600-base_spent))-180
 def save_run(status):
  run['spent_seconds']=base_spent+time.monotonic()-started; run['status']=status; report(out,run)
 def register(name,c=None,parent=None,k=None):
  if name in run['models']:return
  init_state(out,name,c,parent,k); p=load(state_file(out,name)); m=Model(p['config']); total,active=counts(m); del m
  run['models'][name]=dict(step=p['step'],config=p['config'],parameters=total,active_parameters_estimate=active,parent=p['parent'],sha256=sha(state_file(out,name)),history=[]); del p; save_run('running')
 def stage_models(stage):
  if stage==0:return BASE
  if stage==1:return run['promoted']
  if stage==2:return ['up_dense_control','up_moe1','up_moe2']
  return ['dense100','dense50',run['best_shallow']]
 while run['stage']<len(STAGES) and time.monotonic()<deadline:
  stage=run['stage']; label,target=STAGES[stage]; target=min(target//STEP_TOKENS,corpus.m['train_tokens']//STEP_TOKENS)
  names=stage_models(stage)
  for name in names:
   if time.monotonic()>=deadline:break
   if name in CONFIGS:register(name,CONFIGS[name])
   else:register(name,parent=run['best_shallow'],k={'up_dense_control':None,'up_moe1':1,'up_moe2':2}[name])
  if any(n not in run['models'] for n in names):break
  pending=[n for n in names if run['models'][n]['step']<target or not any(h['stage']==stage and h['step']==target for h in run['models'][n]['history'])]
  if not pending:
   if stage==0:
    rank=lambda n:next(h['val']['nll'] for h in reversed(run['models'][n]['history']) if h['stage']==0)
    best=min(SHALLOW,key=rank); moe=min(['moe1','moe2'],key=rank); run['best_shallow']=best; run['promoted']=['dense100','dense50',best,moe]
   run['history'].append(dict(stage=stage,label=label,target_tokens=target*STEP_TOKENS,models=names));run['stage']+=1;save_run('running');continue
  # Round-robin equal token milestones; never promote on incomplete comparisons.
  name=min(pending,key=lambda n:run['models'][n]['step']); m,opt,sc,p=restore(out,name,device)
  if p['step']!=run['models'][name]['step']:raise RuntimeError('Checkpoint and run state out of sync; resume a saved consistent Output')
  print('STAGE',stage,label,name,'from',p['step']*STEP_TOKENS,'to',target*STEP_TOKENS,flush=True)
  if stage==2 and p['step']==p['start_step'] and not any(h['stage']==-1 for h in p['history']):
   initial=evaluate(m,corpus,'val',batches=4,micro=micro,device=device);p['history'].append(dict(stage=-1,step=p['step'],tokens=p['step']*STEP_TOKENS,val=initial,train_seconds=0.,skipped=0));print('BEFORE_ADAPTATION',name,initial,flush=True)
  stop=min(target,p['step']+max(1,5_000_000//STEP_TOKENS)); last=time.monotonic(); tick=last; start_step=p['step']; losses=[]
  while p['step']<stop and time.monotonic()<deadline:
   loss,skip=train_step(m,opt,sc,corpus,p['step'],micro,device); p['step']+=1;p['skipped']+=int(skip);losses.append(loss)
   if p['step']%25==0:print(name,p['step']*STEP_TOKENS,'loss',round(loss,4),'tok/s',round((p['step']-start_step)*STEP_TOKENS/max(time.monotonic()-last,1e-9)),flush=True)
   if time.monotonic()-tick>300:
    p['train_seconds']+=time.monotonic()-last;checkpoint(out,p,m,opt,sc); run['models'][name].update(step=p['step'],sha256=sha(state_file(out,name)),skipped=p['skipped'],train_seconds=p['train_seconds']);save_run('running');tick=last=time.monotonic();start_step=p['step']
  p['train_seconds']+=time.monotonic()-last
  if p['step']==target and time.monotonic()<deadline:
   val=evaluate(m,corpus,'val',batches=4,micro=micro,device=device); h=dict(stage=stage,step=p['step'],tokens=p['step']*STEP_TOKENS,val=val,train_seconds=p['train_seconds'],skipped=p['skipped']);p['history'].append(h); print('VAL',name,h,flush=True)
  checkpoint(out,p,m,opt,sc);run['models'][name].update(step=p['step'],history=p['history'],sha256=sha(state_file(out,name)),skipped=p['skipped'],train_seconds=p['train_seconds']);save_run('running')
  del m,opt,sc,p;gc.collect()
  if device=='cuda':torch.cuda.empty_cache()
 save_run('complete' if run['stage']==len(STAGES) else 'budget_or_session_stop');print('SAVED',run['status'],'hours',run['spent_seconds']/3600,flush=True);return run
