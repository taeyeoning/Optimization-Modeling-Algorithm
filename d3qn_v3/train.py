# 기본 학습 환경, maxrects, D3QN 예제
"""Minimal reproducible berth rescheduling: MaxRects + candidate-based Dueling Double DQN.
No draft/QC/tide/yard constraints; time-space nonoverlap only. Synthetic educational prototype.
"""
import argparse, copy, csv, json, random, time, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from collections import deque
from generate_dummy import sample_eta

ROOT=Path(__file__).resolve().parent
STATE_DIM=10
ACTION_DIM=11
GRID_M=15.0
QUAY_M=2000.0  # feature scaling; actual quay length loaded per dataset

def occupied_length(m):
    return math.ceil(float(m)/GRID_M)*GRID_M

def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))

def rect_overlap(a,b):
    return a[0]<b[1]-1e-9 and b[0]<a[1]-1e-9 and a[2]<b[3]-1e-9 and b[2]<a[3]-1e-9

def intersect(a,b):
    return (max(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),min(a[3],b[3]))

def contains(a,b):
    return a[0]<=b[0]+1e-8 and a[1]>=b[1]-1e-8 and a[2]<=b[2]+1e-8 and a[3]>=b[3]-1e-8

def prune(rects):
    # duplicates and nonmaximal free rectangles
    unique=list(dict.fromkeys(tuple(round(x,5) for x in r) for r in rects if r[1]-r[0]>1e-7 and r[3]-r[2]>1e-7))
    return [r for i,r in enumerate(unique) if not any(j!=i and contains(other,r) for j,other in enumerate(unique))]

def split_free(f, occupied):
    """MaxRects Algorithm II: subtract occupancy using up to four *overlapping* rectangles."""
    if not rect_overlap(f,occupied): return [f]
    t0,t1,p0,p1=f
    a,b,c,d=intersect(f,occupied)
    out=[]
    if a>t0+1e-8: out.append((t0,a,p0,p1))   # before ship
    if b<t1-1e-8: out.append((b,t1,p0,p1))   # after ship
    if c>p0+1e-8: out.append((t0,t1,p0,c))   # below ship
    if d<p1-1e-8: out.append((t0,t1,d,p1))   # above ship
    return out

def maxrects(occupied, window_start, window_end, quay_len):
    """Build maximal free boxes within [window_start,window_end] x [0,quay_len]."""
    free=[(window_start,window_end,0.0,quay_len)]
    for o in occupied:
        if not rect_overlap((window_start,window_end,0,quay_len),o):continue
        new=[]
        for f in free:new.extend(split_free(f,o))
        free=prune(new)
        if not free:break
    return free

class BerthEnv:
    def __init__(self,data_dir,seed=42,events_per_episode=4,max_wait=48.,candidate_cap=48):
        self.rng=random.Random(seed)
        self.baseline=read_csv(Path(data_dir)/'vessels_baseline.csv')
        self.berths={b['berth_id']:float(b.get('usable_length_m') or (int(float(b['quay_length_m'])//GRID_M)*GRID_M)) for b in read_csv(Path(data_dir)/'berths.csv')}
        self.events=read_csv(Path(data_dir)/'eta_events.csv')
        self.events_per_episode=events_per_episode
        self.max_wait=max_wait
        self.candidate_cap=candidate_cap
        self.episode_events=[]; self.index=0; self.schedule={}; self.used=[]
        assert len(self.berths)==1
        assert 85<=len(self.baseline)<=100, f'Expected 85-100 vessels, got {len(self.baseline)}'
        self.quay_len=next(iter(self.berths.values()))
        self.baseline_by_id={v["vessel_id"]:v for v in self.baseline}
        self._validate_base()

    def _validate_base(self):
        for i,a in enumerate(self.baseline):
            assert float(a['start_hour'])>=float(a['eta_hour'])-1e-6
            for b in self.baseline[i+1:]:
                if a['berth_id']==b['berth_id']:
                    assert not rect_overlap(self._rect(a),self._rect(b)), 'Initial baseline collision'

    @staticmethod
    def _rect(v):
        return (float(v['start_hour']),float(v['end_hour']),float(v['position_m']),float(v['position_m'])+occupied_length(v['length_m']))

    def reset(self,random_events=True):
        self.schedule={v['vessel_id']:v.copy() for v in self.baseline}
        self.index=0;self.used=[]
        count=min(self.events_per_episode,len(self.baseline))
        if random_events:
            # Randomize BOTH vessel identities and ETA deltas each episode.
            # Negative/short/long delays ensure some cases are no-op and some require replanning.
            eligible=[v for v in self.baseline if not int(v.get('frozen',0))]
            chosen=self.rng.sample(eligible,min(count,len(eligible)))
            self.episode_events=[]
            for v in chosen:
                _,new_eta=sample_eta(self.rng,float(v['eta_hour']))
                self.episode_events.append((v['vessel_id'],new_eta))
        else:
            self.episode_events=[(x['vessel_id'],float(x['updated_eta_hour'])) for x in self.events[:count]]
        return self._observe()

    def _observe(self):
        # Existing plan stays valid if the vessel can arrive before the booked start.
        # ETA check precedes MaxRects, and skipped changes cause no Action or DQN step.
        while self.index<len(self.episode_events):
            test_vid,test_eta=self.episode_events[self.index]
            current=self.schedule[test_vid]
            if test_eta<=float(current['start_hour'])+1e-8:
                current['eta_hour']=test_eta
                current['waiting_hours']=float(current['start_hour'])-test_eta
                self.index+=1
            else:
                break
        if self.index>=len(self.episode_events):return None
        vid,new_eta=self.episode_events[self.index]
        vessel=self.schedule[vid]
        original=self.baseline_by_id[vid]
        length=occupied_length(vessel['length_m']); dur=float(vessel['handling_hours']);old_t=float(original['start_hour']);old_p=float(original['position_m'])
        n_occupied=sum(1 for v in self.schedule.values() if v['vessel_id']!=vid and float(v['end_hour'])>new_eta and float(v['start_hour'])<new_eta+dur)
        state=np.array([
            new_eta/300., length/QUAY_M, dur/24., old_t/300., old_p/QUAY_M,
            (new_eta-old_t)/48., n_occupied/20.,self.index/max(1,self.events_per_episode),
            self.quay_len/QUAY_M, float(vessel['waiting_hours'])/48.
        ],dtype=np.float32)
        actions=[]
        for berth_id,quay_len in self.berths.items():
            occupied=[self._rect(v) for v in self.schedule.values() if v['vessel_id']!=vid and v['berth_id']==berth_id]
            boxes=maxrects(occupied,new_eta,new_eta+self.max_wait+dur,quay_len)
            for box in boxes:
                if box[3]-box[2]<length-1e-8 or box[1]-box[0]<dur-1e-8:continue
                first=max(new_eta,box[0])
                latest=min(new_eta+self.max_wait,box[1]-dur)
                if first>latest+1e-8:continue
                old_candidate_time=max(first,min(latest,old_t))
                times=sorted({round(first,4),round(old_candidate_time,4),round(latest,4)})
                poses=sorted({float(math.ceil(box[2]/GRID_M)*GRID_M), float(math.floor((box[3]-length)/GRID_M)*GRID_M), float(max(math.ceil(box[2]/GRID_M)*GRID_M,min(math.floor((box[3]-length)/GRID_M)*GRID_M,round(old_p/GRID_M)*GRID_M)))})
                for t in times:
                    for p in poses:
                        if t<new_eta-1e-8 or t+dur>box[1]+1e-8 or p<box[2]-1e-8 or p+length>box[3]+1e-8:continue
                        r=(t,t+dur,p,p+length)
                        if any(rect_overlap(r,o) for o in occupied):continue
                        wait=t-new_eta
                        # Three-objective candidate ordering, consistent with the reward.
                        # All components are illustrative hour-equivalent costs.
                        lateness=max(0.0,t+dur-float(original['end_hour']))
                        modification=(0.25*abs(t-old_t)+0.01*abs(p-old_p)
                                      +2.0*float(berth_id!=original['berth_id']))
                        # candidate descriptors, state-independent shape 11
                        feat=np.array([t/300.,p/QUAY_M,wait/48.,abs(t-old_t)/48.,
                            abs(p-old_p)/QUAY_M,float(berth_id!=original['berth_id']),
                            (box[1]-box[0])/96.,(box[3]-box[2])/QUAY_M,
                            (box[1]-t-dur)/48.,(box[3]-p-length)/QUAY_M,quay_len/QUAY_M],dtype=np.float32)
                        actions.append((wait+lateness+modification,berth_id,float(t),float(p),feat))
        # Duplicate placement can arise from overlapping MaxRects; preserve unique placements.
        unique={}
        for item in actions:
            key=(item[1],round(item[2],4),round(item[3],4))
            if key not in unique or item[0]<unique[key][0]:unique[key]=item
        actions=sorted(unique.values(),key=lambda x:x[0])[:self.candidate_cap]
        if not actions:
            raise RuntimeError(f'No feasible candidate for {vid} after ETA={new_eta:.2f}; extend --max-wait')
        return {'state':state,'actions':np.stack([a[4] for a in actions]),'meta':actions,'vessel':vid,'new_eta':new_eta}

    def step(self,obs,action_index):
        assert obs['vessel']==self.episode_events[self.index][0]
        _,berth,t,p,_=obs['meta'][action_index]
        ship=self.schedule[obs['vessel']]
        original=self.baseline_by_id[obs['vessel']]
        duration=float(ship['handling_hours'])
        ship.update({'berth_id':berth,'position_m':p,'start_hour':t,'end_hour':t+duration,'waiting_hours':t-obs['new_eta'],'eta_hour':obs['new_eta']})
        waiting=t-obs['new_eta']
        late=max(0,t+duration-float(original['end_hour']))
        edit_time=abs(t-float(original['start_hour']))
        edit_pos=abs(p-float(original['position_m']))
        berth_change=float(berth!=original['berth_id'])
        # Three top-level costs only. Modification combines time, position and berth change.
        # Weights are illustrative hour-equivalent values, NOT calibrated to a port.
        modification=0.25*edit_time+0.01*edit_pos+2.0*berth_change
        cost=waiting+late+modification
        reward=-cost/10.
        self.used.append(dict(vessel_id=obs['vessel'],updated_eta_hour=round(obs['new_eta'],3),berth_id=berth,
                         start_hour=round(t,3),end_hour=round(t+duration,3),position_m=round(p,3),
                         reward=round(reward,5),waiting_hours=round(waiting,3),late_hours=round(late,3),
                         baseline_modification_cost=round(modification,3),
                         candidates=len(obs['meta'])))
        self.index+=1
        done=self.index>=len(self.episode_events)
        next_obs=None if done else self._observe()
        return next_obs,reward,done

    def validate(self):
        ships=list(self.schedule.values())
        for i,a in enumerate(ships):
            assert float(a['start_hour'])+1e-6>=float(a['eta_hour']),f'ETA violation {a["vessel_id"]}'
            assert float(a['position_m'])>=0 and float(a['position_m'])+occupied_length(a['length_m'])<=self.berths[a['berth_id']]+1e-6
            for b in ships[i+1:]:
                if a['berth_id']==b['berth_id']:
                    assert not rect_overlap(self._rect(a),self._rect(b)),f'Collision {a["vessel_id"]} {b["vessel_id"]}'
        return True

class CandidateDuelingNet(nn.Module):
    def __init__(self,hidden=96):
        super().__init__()
        self.state_encoder=nn.Sequential(nn.Linear(STATE_DIM,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.value=nn.Sequential(nn.Linear(hidden,hidden//2),nn.ReLU(),nn.Linear(hidden//2,1))
        self.advantage=nn.Sequential(nn.Linear(hidden+ACTION_DIM,hidden),nn.ReLU(),nn.Linear(hidden,1))
    def forward(self,states,actions,mask):
        # states [B,S], actions [B,K,A], mask [B,K]
        h=self.state_encoder(states)
        v=self.value(h)
        concat=torch.cat([h.unsqueeze(1).expand(-1,actions.size(1),-1),actions],dim=-1)
        advantage=self.advantage(concat).squeeze(-1)
        mean=(advantage*mask).sum(dim=1,keepdim=True)/mask.sum(dim=1,keepdim=True).clamp(min=1)
        q=v+advantage-mean
        return q.masked_fill(~mask,-1e9)

class DualReplayBuffer:
    """Two experience queues: ETA-changed vessels and directly affected neighbors.

    Uniform sampling *within* each queue. This is stratified experience replay,
    not TD-error based prioritized replay. The target batch mix is configurable.
    """
    TYPES = ('eta_changed', 'conflict_neighbor')

    def __init__(self, capacity=100000, neighbor_ratio=0.5, seed=42):
        if capacity < 2:
            raise ValueError('Replay capacity must be at least 2')
        if not 0.0 <= neighbor_ratio <= 1.0:
            raise ValueError('neighbor_ratio must be between 0 and 1')
        self.rng = random.Random(seed)
        self.neighbor_ratio = float(neighbor_ratio)
        neighbor_cap = capacity // 2
        self.buffers = {
            'eta_changed': deque(maxlen=capacity-neighbor_cap),
            'conflict_neighbor': deque(maxlen=neighbor_cap),
        }
        self.added = {key: 0 for key in self.TYPES}
        self.sampled = {key: 0 for key in self.TYPES}

    def append(self, transition, kind='eta_changed'):
        if kind not in self.buffers:
            raise ValueError(f'Invalid replay type: {kind}')
        self.buffers[kind].append(transition)
        self.added[kind] += 1

    def __len__(self):
        return sum(map(len, self.buffers.values()))

    def sample(self, batch_size):
        if len(self) < batch_size:
            raise ValueError('Not enough experiences for requested batch')
        eta = self.buffers['eta_changed']
        neighbor = self.buffers['conflict_neighbor']
        target_neighbor = round(batch_size * self.neighbor_ratio)
        n_neighbor = min(len(neighbor), target_neighbor)
        n_eta = min(len(eta), batch_size - n_neighbor)
        # Fill the shortfall from whichever buffer has unused capacity.
        remaining = batch_size - n_neighbor - n_eta
        if remaining:
            extra_neighbor = min(remaining, len(neighbor)-n_neighbor)
            n_neighbor += extra_neighbor
            remaining -= extra_neighbor
        if remaining:
            n_eta += min(remaining, len(eta)-n_eta)
        assert n_eta + n_neighbor == batch_size
        batch = self.rng.sample(eta, n_eta) + self.rng.sample(neighbor, n_neighbor)
        self.rng.shuffle(batch)
        self.sampled['eta_changed'] += n_eta
        self.sampled['conflict_neighbor'] += n_neighbor
        return batch

    def stats(self):
        return {
            'eta_size': len(self.buffers['eta_changed']),
            'neighbor_size': len(self.buffers['conflict_neighbor']),
            'eta_added': self.added['eta_changed'],
            'neighbor_added': self.added['conflict_neighbor'],
            'eta_sampled': self.sampled['eta_changed'],
            'neighbor_sampled': self.sampled['conflict_neighbor'],
        }


class D3QNAgent:
    def __init__(self,seed=42,lr=0.0005,gamma=0.97,batch_size=32,buffer_size=20000,neighbor_ratio=0.5):
        torch.manual_seed(seed);self.rng=random.Random(seed)
        self.device=torch.device('cpu')
        self.online=CandidateDuelingNet().to(self.device)
        self.target=CandidateDuelingNet().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.opt=torch.optim.Adam(self.online.parameters(),lr=lr)
        self.memory=DualReplayBuffer(buffer_size,neighbor_ratio,seed=seed);self.batch_size=batch_size;self.gamma=gamma
        self.update_count=0
    def act(self,obs,epsilon=0.):
        if self.rng.random()<epsilon:return self.rng.randrange(len(obs['actions']))
        with torch.no_grad():
            s=torch.from_numpy(obs['state']).unsqueeze(0)
            a=torch.from_numpy(obs['actions']).unsqueeze(0)
            mask=torch.ones((1,len(obs['actions'])),dtype=torch.bool)
            return int(self.online(s,a,mask).argmax(dim=1).item())
    def remember(self,obs,idx,reward,next_obs,done,experience_type='eta_changed'):
        transition=(obs['state'].copy(),obs['actions'].copy(),int(idx),float(reward),
                    None if next_obs is None else next_obs['state'].copy(),
                    None if next_obs is None else next_obs['actions'].copy(),bool(done))
        self.memory.append(transition, experience_type)
    @staticmethod
    def pack(states,actions):
        batch=len(states);k=max(len(a) for a in actions)
        st=torch.tensor(np.stack(states),dtype=torch.float32)
        ac=torch.zeros((batch,k,ACTION_DIM),dtype=torch.float32)
        mask=torch.zeros((batch,k),dtype=torch.bool)
        for i,a in enumerate(actions):ac[i,:len(a)]=torch.from_numpy(a);mask[i,:len(a)]=True
        return st,ac,mask
    def learn(self):
        if len(self.memory)<self.batch_size:return None
        batch=self.memory.sample(self.batch_size)
        s,a,idx,r,s2,a2,done=zip(*batch)
        st,ac,mask=self.pack(s,a)
        pred=self.online(st,ac,mask).gather(1,torch.tensor(idx).view(-1,1)).squeeze(1)
        targets=torch.tensor(r,dtype=torch.float32)
        live=[i for i,d in enumerate(done) if not d]
        if live:
            ns,na,nmask=self.pack([s2[i] for i in live],[a2[i] for i in live])
            with torch.no_grad():
                best=self.online(ns,na,nmask).argmax(1,keepdim=True)
                next_q=self.target(ns,na,nmask).gather(1,best).squeeze(1)
                targets[torch.tensor(live)]+=self.gamma*next_q
        loss=F.smooth_l1_loss(pred,targets)
        self.opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(),5.)
        self.opt.step();self.update_count+=1
        if self.update_count%100==0:self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

def rollout(env,agent,epsilon=0.,train=False):
    obs=env.reset(random_events=train)
    total=0.; losses=[]
    while obs is not None:
        idx=agent.act(obs,epsilon)
        next_obs,r,done=env.step(obs,idx)
        total+=r
        if train:
            agent.remember(obs,idx,r,next_obs,done)
            loss=agent.learn()
            if loss is not None:losses.append(loss)
        obs=next_obs
    env.validate()
    return total,float(np.mean(losses)) if losses else 0.

def evaluate(env,agent,episodes=5):
    rewards=[]
    plans=[]
    for _ in range(episodes):
        r,_=rollout(env,agent,train=False)
        rewards.append(r)
        plans=list(env.used)
    return float(np.mean(rewards)),plans

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--episodes',type=int,default=250)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--events-per-episode',type=int,default=4)
    parser.add_argument('--max-wait',type=float,default=48.)
    parser.add_argument('--candidate-cap',type=int,default=48)
    parser.add_argument('--eval-episodes',type=int,default=3)
    parser.add_argument('--data-dir',default=str(ROOT/'data'))
    parser.add_argument('--out',default=str(ROOT/'results'))
    args=parser.parse_args()
    random.seed(args.seed);np.random.seed(args.seed);torch.set_num_threads(1)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    env=BerthEnv(args.data_dir,args.seed,args.events_per_episode,args.max_wait,args.candidate_cap)
    agent=D3QNAgent(args.seed)
    print(f'[DATA] {len(env.baseline)} vessels, {len(env.events)} ETA events, {len(env.berths)} berths')
    pre,pre_plan=evaluate(env,agent,args.eval_episodes)
    print(f'[BASELINE] Untrained policy reward: {pre:.4f}')
    logs=[];start=time.time()
    for ep in range(1,args.episodes+1):
        epsilon=max(0.05,0.9*(0.992**(ep-1)))
        reward,loss=rollout(env,agent,epsilon,True)
        logs.append({'episode':ep,'reward':round(reward,5),'loss':round(loss,6),'epsilon':round(epsilon,5)})
        if ep==1 or ep%max(1,args.episodes//10)==0:
            print(f'[TRAIN] ep={ep:4d}/{args.episodes} reward={reward:8.3f} loss={loss:.5f} eps={epsilon:.3f} elapsed={time.time()-start:.1f}s',flush=True)
    post,plan=evaluate(env,agent,args.eval_episodes)
    print(f'[EVAL] Untrained={pre:.4f}, trained={post:.4f} (higher is better; not guaranteed)')
    torch.save({'online':agent.online.state_dict(),'state_dim':STATE_DIM,'action_dim':ACTION_DIM},out/'d3qn_model.pt')
    for filename,rows in [('train_log.csv',logs),('test_replan.csv',plan),('test_replan_untrained.csv',pre_plan)]:
        if rows:
            with open(out/filename,'w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with open(out/'summary.json','w',encoding='utf-8') as f:
        json.dump({'vessels':len(env.baseline),'event_pool':len(env.events),'episodes':args.episodes,
                   'events_per_episode':args.events_per_episode,'untrained_reward':pre,'trained_reward':post,
                   'runtime_seconds':round(time.time()-start,2),'constraints':'time-space only; no QC, draft, tide, yard'},f,indent=2,ensure_ascii=False)
    print(f'[DONE] Outputs: {out}')

if __name__=='__main__':main()
