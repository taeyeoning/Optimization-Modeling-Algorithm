# ETA 변경 +  직접 충돌 선박 재배치 환경
"""Extended berth rescheduling: allow the changed ship OR its directly conflicting ship to move.
This is NOT an unrestricted cascading/chain-recovery optimizer. Pool = ETA-invalid ships
and directly conflicting neighbors under tentative ETA-shifted positions.
"""
import math
import random
import numpy as np
from train import BerthEnv, GRID_M, QUAY_M, occupied_length, maxrects, rect_overlap
from generate_dummy import sample_eta

class ExtendedBerthEnv(BerthEnv):
    def __init__(self, data_dir, seed=42, min_events=1, max_events=20, max_wait=72.,
                 candidate_cap=96, per_vessel_cap=5, eta_mode='structured'):
        super().__init__(data_dir, seed=seed, events_per_episode=max_events,
                         max_wait=max_wait, candidate_cap=candidate_cap)
        self.min_events=min_events
        self.max_events=max_events
        self.per_vessel_cap=per_vessel_cap
        self.eta_mode=eta_mode
        self.pending={}
        self.affected=set()
        self.changed=set()
        self.skipped=set()
        self.direct_conflicts=set()
        self.initial_conflict_pairs=[]
        self.completed=0

    def _pick_events(self, random_events):
        if random_events:
            eligible=[v for v in self.baseline if not int(v.get('frozen',0))]
            count=min(len(eligible), self.rng.randint(self.min_events,self.max_events))
            chosen=self.rng.sample(eligible,count)
            events=[]
            for v in chosen:
                _,eta=sample_eta(self.rng,float(v['eta_hour']),self.eta_mode)
                events.append((v['vessel_id'],eta))
            return events
        # Fixed test/validation events, choose deterministic subset of dataset-specific CSV
        return [(e['vessel_id'],float(e['updated_eta_hour']))
                for e in self.events[:min(self.max_events,len(self.events))]]

    def reset(self, random_events=True):
        self.schedule={v['vessel_id']:v.copy() for v in self.baseline}
        self.episode_events=self._pick_events(random_events)
        self.changed={vid for vid,_ in self.episode_events}
        self.pending={}
        self.used=[]
        self.affected=set()
        self.skipped=set()
        self.direct_conflicts=set()
        self.initial_conflict_pairs=[]
        self.completed=0
        # Apply updated ETAs simultaneously. No-op earlier arrivals keep their old berth.
        eta_by_id=dict(self.episode_events)
        for vid,eta in self.episode_events:
            self.schedule[vid]['eta_hour']=eta
            self.schedule[vid]['waiting_hours']=float(self.schedule[vid]['start_hour'])-eta
        affected={vid for vid,eta in self.episode_events
                  if eta>float(self.baseline_by_id[vid]['start_hour'])+1e-9}
        self.skipped=self.changed-affected
        # Detect direct conflicts in a tentative plan in which late arrivals move to their new ETA
        # while keeping old berth positions and handling durations.
        tentative={}
        for vid,v in self.schedule.items():
            start=max(float(v['start_hour']),float(v['eta_hour'])) if vid in affected else float(v['start_hour'])
            dur=float(v['handling_hours'])
            tentative[vid]=(start,start+dur,float(v['position_m']),float(v['position_m'])+occupied_length(v['length_m']))
        ids=list(tentative)
        for i,va in enumerate(ids):
            for vb in ids[i+1:]:
                if not rect_overlap(tentative[va],tentative[vb]):continue
                if va not in affected and vb not in affected:continue
                self.initial_conflict_pairs.append((va,vb))
                self.direct_conflicts.update((va,vb))
        # All ETA-invalid vessels + direct neighbors are eligible for re-placement.
        # The agent chooses the ordering and location, including retaining neighbor's original slot.
        self.affected=affected | self.direct_conflicts
        for vid in self.affected:
            self.pending[vid]=self.schedule.pop(vid)
        return self._observe()

    def _cost(self, v, t, p, eta):
        old=self.baseline_by_id[v['vessel_id']]
        dur=float(v['handling_hours'])
        wait=max(0.,t-eta)
        delay=max(0.,t+dur-float(old['end_hour']))
        modify=0.25*abs(t-float(old['start_hour']))+0.01*abs(p-float(old['position_m']))
        return wait, delay, modify, wait+delay+modify

    def _candidates_for(self, vid):
        ship=self.pending[vid]
        eta=float(ship['eta_hour'])
        dur=float(ship['handling_hours'])
        length=occupied_length(ship['length_m'])
        old=self.baseline_by_id[vid]
        old_t=float(old['start_hour']); old_p=float(old['position_m'])
        occupied=[self._rect(v) for v in self.schedule.values()]
        # If a direct neighbor has unchanged ETA, its old slot is explicitly included as a candidate.
        outputs=[]
        search_wait=self.max_wait
        # Extend horizon if necessary, rather than silently dropping vessels.
        for attempt in range(3):
            boxes=maxrects(occupied,eta,eta+search_wait+dur,self.quay_len)
            by_position={}
            for box in boxes:
                if box[3]-box[2]<length-1e-8 or box[1]-box[0]<dur-1e-8:continue
                first=max(eta,box[0]);last=min(eta+search_wait,box[1]-dur)
                if first>last+1e-8:continue
                times={round(first,4),round(max(first,min(last,old_t)),4),round(last,4)}
                lo=math.ceil((box[2]-1e-8)/GRID_M)*GRID_M
                hi=math.floor((box[3]-length+1e-8)/GRID_M)*GRID_M
                if lo>hi+1e-8:continue
                pos={float(lo),float(hi),float(max(lo,min(hi,round(old_p/GRID_M)*GRID_M)))}
                for t in times:
                    for p in pos:
                        r=(t,t+dur,p,p+length)
                        if t<eta-1e-8 or t+dur>box[1]+1e-7 or p<box[2]-1e-8 or p+length>box[3]+1e-8:continue
                        if any(rect_overlap(r,o) for o in occupied):continue
                        wait,delay,mod,cost=self._cost(ship,t,p,eta)
                        feat=np.array([
                            eta/300., length/QUAY_M, dur/24., t/300., p/QUAY_M,
                            wait/48.,delay/48.,abs(t-old_t)/48.,abs(p-old_p)/QUAY_M,
                            mod/20.,float(vid in self.changed)
                        ],dtype=np.float32)
                        key=(round(t,4),round(p,4))
                        item=(cost,vid,float(t),float(p),feat,wait,delay,mod)
                        if key not in by_position or item[0]<by_position[key][0]:by_position[key]=item
            outputs=sorted(by_position.values(),key=lambda x:(x[0],x[2],x[3]))
            if outputs:break
            search_wait*=2
        if not outputs:
            raise RuntimeError(f'No placement for {vid}; try longer horizon')
        # Include a cheap and a varied alternative: preserve at least 1 option per ship.
        if len(outputs)>self.per_vessel_cap:
            selected=outputs[:max(1,self.per_vessel_cap-2)]
            selected.extend([outputs[len(outputs)//2],outputs[-1]])
            outputs=list({(i[2],i[3]):i for i in selected}.values())
        return outputs

    def _observe(self):
        if not self.pending:return None
        pending=list(self.pending)
        total=len(self.baseline)
        avg_eta=sum(float(self.pending[vid]['eta_hour']) for vid in pending)/len(pending)
        avg_length=sum(occupied_length(self.pending[vid]['length_m']) for vid in pending)/len(pending)
        max_delay=max(abs(float(self.pending[vid]['eta_hour'])-float(self.baseline_by_id[vid]['eta_hour'])) for vid in pending)
        state=np.array([
            self.quay_len/QUAY_M,total/100.,len(pending)/30.,len(self.episode_events)/20.,
            self.completed/30.,avg_eta/300.,avg_length/QUAY_M,max_delay/48.,
            len(self.schedule)/100.,len(self.direct_conflicts)/30.
        ],dtype=np.float32)
        all_candidates=[]
        for vid in sorted(pending):
            all_candidates.extend(self._candidates_for(vid))
        # Fair coverage: at least one action per remaining ship, other slots sorted by heuristic cost.
        best={}
        for item in all_candidates:
            if item[1] not in best or item[0]<best[item[1]][0]:best[item[1]]=item
        first=list(best.values())
        extras=sorted([x for x in all_candidates if x is not best[x[1]]],key=lambda x:x[0])
        cap=max(self.candidate_cap,len(first))
        chosen=first+extras[:max(0,cap-len(first))]
        chosen.sort(key=lambda x:(x[0],x[1],x[2],x[3]))
        return {'state':state,'actions':np.stack([x[4] for x in chosen]),'meta':chosen,
                'remaining':len(self.pending),'candidate_ships':len(best)}

    def step(self,obs,action_index):
        cost,vid,t,p,feat,wait,delay,mod=obs['meta'][int(action_index)]
        ship=self.pending.pop(vid)
        old=self.baseline_by_id[vid]
        dur=float(ship['handling_hours'])
        eta=float(ship['eta_hour'])
        ship.update({'position_m':p,'start_hour':t,'end_hour':t+dur,
                     'etd_hour':t+dur,'waiting_hours':wait})
        assert t>=eta-1e-8
        assert not any(rect_overlap(self._rect(ship),self._rect(other)) for other in self.schedule.values())
        self.schedule[vid]=ship
        self.completed+=1
        # Reward cost difference vs original waiting cost, avoiding rewards for arbitrary pool size.
        old_wait=max(0.,float(old['start_hour'])-float(old['eta_hour']))
        reward=-(cost-old_wait)/10.
        self.used.append(dict(vessel_id=vid,eta_changed=int(vid in self.changed),
                              direct_conflict_neighbor=int(vid not in self.changed),
                              updated_eta_hour=round(eta,3),start_hour=round(t,3),
                              end_hour=round(t+dur,3),position_m=round(p,3),
                              original_start_hour=float(old['start_hour']),
                              original_position_m=float(old['position_m']),
                              moved=int(abs(t-float(old['start_hour']))>1e-6 or abs(p-float(old['position_m']))>1e-6),
                              reward=round(reward,6),waiting_hours=round(wait,4),
                              late_hours=round(delay,4),baseline_modification_cost=round(mod,4),
                              candidates=len(obs['meta'])))
        next_obs=self._observe()
        return next_obs,reward,next_obs is None

    def validate(self):
        assert not self.pending,'Unplaced vessels remain'
        return super().validate()

    def metrics(self):
        self.validate()
        total_wait=0.;total_late=0.;total_mod=0.
        for vid,v in self.schedule.items():
            w,d,m,_=self._cost(v,float(v['start_hour']),float(v['position_m']),float(v['eta_hour']))
            total_wait+=w;total_late+=d;total_mod+=m
        return {'total_wait_h':total_wait,'total_departure_delay_h':total_late,
                'total_modification_cost':total_mod,
                'total_cost':total_wait+total_late+total_mod,
                'eta_changed_count':len(self.changed),
                'affected_count':len(self.affected),
                'neighbor_count':len(self.direct_conflicts-self.changed),
                'moved_count':sum(x['moved'] for x in self.used),
                'collision_pairs_detected':len(self.initial_conflict_pairs)}
