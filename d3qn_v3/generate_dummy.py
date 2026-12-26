# 선박, 선석, eta 변경 데이터 생성하는 파일
"""Generate multiple *independent* 85~100 vessel / 1500~2000m training/evaluation CSV datasets."""
import argparse, csv, math, random
from pathlib import Path

GRID=15
COUNTS=(85,90,95,100)
QUAYS=(1500,1755,2000)
PRODUCTIVITY=72
SHIP_PROFILES={
    'small': (35, (160,230), (520,2200), 1, (2,3)),
    'medium': (40, (230,320), (1350,4500), 2, (4,5)),
    'large': (25, (320,400), (2750,7350), 3, (5,7)),
}
ETA_PROFILES={
    'routine': (56, 0.35, 3.0),
    'volatile': (32, 1.25, 6.4),
    'disruption': (12, 4.0, 9.0),
}

def sample_eta(rng, original_eta, mode='structured'):
    if mode=='legacy':
        delta=rng.choice((-5.,-3.,-1.,0.5,1.,2.,3.,5.,8.,12.,18.,24.))
        return 'legacy', max(0.,round(original_eta+delta+rng.uniform(-0.5,0.5),3))
    kind=rng.choices(tuple(ETA_PROFILES), weights=[p[0] for p in ETA_PROFILES.values()])[0]
    _,mean,std=ETA_PROFILES[kind]
    error=rng.gauss(mean,std)
    return kind, max(0.,round(original_eta+error,3))

def occupied(m): return math.ceil(float(m)/GRID)*GRID

def collides(a,b):
    return (a['start_hour']<b['end_hour'] and b['start_hour']<a['end_hour'] and
            a['position_m'] < b['position_m']+occupied(b['length_m']) and
            b['position_m'] < a['position_m']+occupied(a['length_m']))

def write(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def generate_one(out,n,quay,seed,split):
    rng=random.Random(seed)
    out.mkdir(parents=True,exist_ok=True)
    usable=quay//GRID*GRID
    vessels=[]
    # Day-long planning horizon: temporal competition, real ETA-based placement.
    horizon=240.0
    arrivals=[]
    for i in range(n):
        kind=rng.choices(tuple(SHIP_PROFILES), weights=[p[0] for p in SHIP_PROFILES.values()])[0]
        _,length_range,cargo_range,min_qc,max_qc_range=SHIP_PROFILES[kind]
        max_qc=rng.randint(*max_qc_range)
        cargo=rng.randint(*cargo_range)
        setup=rng.choice((0.5,1.0))
        duration=round(setup+cargo/(max_qc*PRODUCTIVITY),3)
        eta=round(rng.uniform(0,horizon-16),1)
        arrivals.append(dict(vessel_id=f'V{i+1:04d}',eta_hour=eta,
                             length_m=rng.randint(*length_range), vessel_class=kind,
                             cargo_teu=cargo,min_qc=min_qc,max_qc=max_qc,qc_required=max_qc,
                             setup_hours=setup,productivity_teu_per_qc_hour=PRODUCTIVITY,
                             handling_hours=duration,draft_m=round(rng.uniform(7,12.5),1),
                             priority=rng.randint(1,5), berth_id='B1',frozen=0))
    for vessel in sorted(arrivals,key=lambda v:(v['eta_hour'],-v['priority'],v['vessel_id'])):
        eta=vessel['eta_hour']
        dur=vessel['handling_hours']
        length=vessel['length_m']
        occ=occupied(length)
        positions=list(range(0,int(usable-occ)+1,GRID))
        rng.shuffle(positions)
        # Find earliest time increment yielding a nonoverlapping position.
        choice=None
        for step in range(0,193):
            t=round(eta+step*.5,2)
            for p in positions:
                proposed={'start_hour':t,'end_hour':round(t+dur,3),'position_m':p,'length_m':length}
                if not any(collides(proposed,v) for v in vessels):
                    choice=proposed;break
            if choice is not None:break
        if choice is None: raise RuntimeError(f'Unable to allocate {vessel["vessel_id"]}, quay={quay}')
        vessel.update(choice,etd_hour=choice['end_hour'],
                      waiting_hours=round(choice['start_hour']-eta,2))
        vessels.append(vessel)
    vessels.sort(key=lambda v:(v['start_hour'],v['vessel_id']))
    events=[]
    pool=vessels.copy();rng.shuffle(pool)
    for idx,v in enumerate(pool[:max(20,round(n*.35))],1):
        # Include unchanged-feasible, delayed-but-no-overlap, and genuinely displaced cases.
        # Later training can sample entirely new perturbations, independent of this seed pool.
        eta_type,new_eta=sample_eta(rng,v['eta_hour'])
        start=max(v['start_hour'],new_eta)
        proposed={**v,'start_hour':start,'end_hour':round(start+v['handling_hours'],3)}
        blockers=[other['vessel_id'] for other in vessels if other['vessel_id']!=v['vessel_id'] and collides(proposed,other)]
        events.append({'event_id':f'E{idx:03d}','vessel_id':v['vessel_id'],
                       'original_eta_hour':v['eta_hour'],'updated_eta_hour':new_eta,
                       'eta_delay_hours':round(new_eta-v['eta_hour'],3),'original_start_hour':v['start_hour'],
                       'eta_type':eta_type,
                       'baseline_invalid_eta':int(new_eta>v['start_hour']),
                       'naive_shift_overlap_count':len(blockers),'naive_shift_overlap_vessels':';'.join(blockers),
                       'trigger_hour':max(0.,round(min(v['start_hour'],new_eta)-1,2))})
    events.sort(key=lambda e:(e['trigger_hour'],e['event_id']))
    write(out/'vessels_baseline.csv',vessels,list(vessels[0]))
    write(out/'berths.csv',[{'berth_id':'B1','quay_length_m':quay,'usable_length_m':usable,'grid_m':GRID}],['berth_id','quay_length_m','usable_length_m','grid_m'])
    write(out/'eta_events.csv',events,list(events[0]))
    for i,a in enumerate(vessels):
        assert a['start_hour']>=a['eta_hour']
        assert a['position_m']%GRID==0 and a['position_m']+occupied(a['length_m'])<=usable
        for b in vessels[i+1:]: assert not collides(a,b)
    return {'name':out.name,'split':split,'seed':seed,'vessels':n,'quay_m':quay,'usable_m':usable,'grid_cells':usable//GRID,'eta_events':len(events),'baseline_invalid_eta_events':sum(e['baseline_invalid_eta'] for e in events),'naive_shift_collision_events':sum(e['naive_shift_overlap_count']>0 for e in events),
            **{f'{kind}_vessels':sum(v['vessel_class']==kind for v in vessels) for kind in SHIP_PROFILES},
            **{f'{kind}_events':sum(e['eta_type']==kind for e in events) for kind in ETA_PROFILES}}

def generate_all(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    manifest=[]
    # All size combinations are provided independently in each split (36 datasets).
    for split,base_seed in [('train',10000),('val',20000),('test',30000)]:
        for n in COUNTS:
            for q in QUAYS:
                seed=base_seed+n*37+q
                folder=root/split/f'n{n}_q{q}'
                manifest.append(generate_one(folder,n,q,seed,split))
    write(root/'manifest.csv',manifest,list(manifest[0].keys()))
    print(f'Created {len(manifest)} independent datasets under {root}')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(Path(__file__).resolve().parent/'data_structured'));args=p.parse_args()
    generate_all(args.out)
