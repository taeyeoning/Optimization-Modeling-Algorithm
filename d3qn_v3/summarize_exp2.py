#!/usr/bin/env python3
"""Generate PPT-ready tables and curves from saved experiment2 CSV, safe to re-run after interruption."""
import argparse,csv,json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def rows(path):
    if not path.exists():return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def num(v):
    try:return float(v)
    except (TypeError,ValueError):return float('nan')
def save(path,data):
    if not data:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path(__file__).parent/'results_exp2');a=p.parse_args()
    root=a.results;report=root/'ppt_ready';report.mkdir(parents=True,exist_ok=True)
    curves=[];model_results=[];profile=[];data=[]
    for seed_dir in sorted(set(root.glob('model_*/seed_*')) | set(root.glob('run_*/model_*/seed_*'))):
        model=seed_dir.parent.name.replace('model_','');seed=int(seed_dir.name.replace('seed_',''))
        train=rows(seed_dir/'train_detailed.csv');val=rows(seed_dir/'validation_history.csv');test=rows(seed_dir/'final_test_scenarios.csv')
        if not train:continue
        final=train[-1]
        r={'model':model,'seed':seed,'episodes':int(num(final['episode'])),
           'train_hours':round(num(final['train_elapsed_seconds'])/3600,4),
           'actions':int(sum(num(z['actions']) for z in train)),
           'updates':int(sum(num(z['optimizer_updates']) for z in train)),
           'eta_events':int(sum(num(z['eta_changed_count']) for z in train)),
           'best_val_reward_per_eta':max([num(z['score_per_eta']) for z in val],default=float('nan')),
           'best_val_episode':int(num(max(val,key=lambda z:num(z['score_per_eta']))['episode'])) if val else '',
           'test_scenarios':len(test),
           'test_reward_per_eta':(sum(num(x['reference_reward']) for x in test)/max(1,sum(num(x['eta_changed_count']) for x in test))) if test else float('nan'),
           'test_mean_total_cost':statistics.mean(num(x['total_cost']) for x in test) if test else float('nan'),
           'test_mean_wait':statistics.mean(num(x['total_wait_h']) for x in test) if test else float('nan'),
           'test_mean_late':statistics.mean(num(x['total_departure_delay_h']) for x in test) if test else float('nan'),
           'test_mean_mod':statistics.mean(num(x['total_modification_cost']) for x in test) if test else float('nan')}
        model_results.append(r)
        for row in train:
            for k in ('maxrects','rect_overlap','maxrects_prune','q_inference','q_training_forward_target','optimizer_backward_step','replay_sample','state18_features'):
                profile.append(dict(model=model,seed=seed,episode=row['episode'],component=k,
                     calls=row.get(k+'_calls',0),elapsed_ms=row.get(k+'_ms',0)))
        for row in val:
            curves.append(dict(model=model,seed=seed,episode=int(num(row['episode'])),
                  val_reward_per_eta=num(row['score_per_eta']),
                  elapsed_hours=num(row['elapsed_train_seconds'])/3600))
    save(report/'01_seed_training_test_comparison.csv',model_results)
    save(report/'02_validation_curves.csv',curves)
    save(report/'03_component_timing_by_episode.csv',profile)
    grouped={}
    for row in model_results:grouped.setdefault(row['model'],[]).append(row)
    summary=[]
    for model,items in sorted(grouped.items()):
        scores=[x['test_reward_per_eta'] for x in items]
        summary.append(dict(model=model,seeds=len(items),mean_test_reward_per_eta=statistics.mean(scores),
             std_test_reward_per_eta=statistics.stdev(scores) if len(scores)>1 else '',
             mean_test_cost=statistics.mean(x['test_mean_total_cost'] for x in items),
             mean_train_hours=statistics.mean(x['train_hours'] for x in items),
             mean_episodes=statistics.mean(x['episodes'] for x in items)))
    save(report/'00_model_summary.csv',summary)
    greedy=rows(root/'greedy_test_scenarios.csv')
    if not greedy:
        for path in sorted(root.glob('run_*/greedy_test_scenarios.csv')):
            greedy=rows(path)
            if greedy:break
    if greedy:
        r=sum(num(x['reference_reward']) for x in greedy)/max(1,sum(num(x['eta_changed_count']) for x in greedy))
        (report/'greedy_reference.txt').write_text(f'Greedy reward per ETA event: {r:.8f}\n',encoding='utf-8')
    for model in sorted({r['model'] for r in curves}):
        plt.figure(figsize=(9,5))
        for seed in sorted({r['seed'] for r in curves if r['model']==model}):
            selected=[r for r in curves if r['model']==model and r['seed']==seed]
            plt.plot([x['episode'] for x in selected],[x['val_reward_per_eta'] for x in selected],label=f'seed {seed}',marker='.',markersize=3)
        plt.xlabel('Training episode');plt.ylabel('Validation reward per ETA event (higher is better)')
        plt.title(f'Model {model}: checkpoint validation');plt.legend();plt.grid(alpha=.25);plt.tight_layout()
        plt.savefig(report/f'model_{model}_validation.png',dpi=140);plt.close()
    lines=['# Experiment 2: report guide','',
      '00_model_summary.csv: per-model mean/std test reward and runtime.',
      '01_seed_training_test_comparison.csv: episodes, steps, updates and cost components by seed.',
      '02_validation_curves.csv and PNGs: fixed validation scenarios at checkpoints.',
      '03_component_timing_by_episode.csv: recorded instrumentation and call counts.',
      'Per-seed/train_detailed.csv: every training episode, loss/TD/error/Q/epsilon/ETA counts.',
      'Per-seed/final_test_scenarios.csv: each of the final matched scenarios.',
      'Per-seed/final_test_actions.csv: detailed chosen-action vs immediate-cost greedy action.',
      'Final legality: environment validate() asserts ETA/berth/nonoverlap, an exception is an unsuccessful run.',
      'Measurement times are inclusive and nested; do not sum as mutually exclusive shares.',
      'Use the shared reference_reward or total_cost to compare B, E, and F.',
      'No claim of proven convergence, inference requires replicated experiments.']
    (report/'READ_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Report:',report,'seeds:',len(model_results),'models:',len(grouped))
if __name__=='__main__':main()
