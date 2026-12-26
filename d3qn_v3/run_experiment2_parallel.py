#!/usr/bin/env python3
"""Parallel launcher: isolated child run for every (model,seed), live console and error logs."""
import argparse,csv,json,os,subprocess,sys,time,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent

def write_csv(path,items):
    if not items:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)

def run(item,args,extra):
    model,seed=item;folder=args.out/f'run_{model}_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'experiment_summary.json').exists():
        print(f'[SKIP] complete {model}/{seed}',flush=True)
        return dict(model=model,seed=seed,exit_code=0,status='already_complete',elapsed_sec=0,folder=str(folder))
    cmd=[sys.executable,'-u',str(ROOT/'experiment2.py'),'--models',model,'--seeds',str(seed),
         '--episodes',str(args.episodes),'--max-hours-per-run',str(args.max_hours_per_run),
         '--out',str(folder),'--eval-every',str(args.eval_every),'--torch-threads',str(args.torch_threads)]+extra
    env=os.environ.copy();env.update(OMP_NUM_THREADS=str(args.torch_threads),MKL_NUM_THREADS=str(args.torch_threads),
                                    OPENBLAS_NUM_THREADS=str(args.torch_threads),PYTHONUNBUFFERED='1')
    print(f'[LAUNCH] {model}/{seed}: {args.episodes} ep max {args.max_hours_per_run} h',flush=True)
    t0=time.monotonic();rc=-1
    with (folder/'console.log').open('a',encoding='utf-8') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              bufsize=1,text=True,encoding='utf-8',errors='replace')
        for line in proc.stdout:
            log.write(line);log.flush()
            if '[VAL]' in line or '[START]' in line or '[DONE]' in line or '[FAILED]' in line:
                print(f'[{model}/{seed}] {line.rstrip()}',flush=True)
        rc=proc.wait()
    return dict(model=model,seed=seed,exit_code=rc,status='ok' if rc==0 else 'failed',
                elapsed_sec=round(time.monotonic()-t0,1),folder=str(folder))

def auto_summarize(out, label):
    """Refresh PPT-ready exports from currently available completed runs."""
    cmd=[sys.executable, str(ROOT/'summarize_exp2.py'), '--results', str(out)]
    try:
        result=subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', check=False)
        if result.returncode:
            error_path=out/'AUTO_SUMMARY_ERRORS.log'
            with error_path.open('a', encoding='utf-8') as f:
                f.write(f'\n[{label}] exit={result.returncode}\n{result.stdout}\n{result.stderr}\n')
            print(f'[REPORT WARNING] {label}: summary failed; see {error_path}', flush=True)
        else:
            print(f'[REPORT UPDATED] {label}: {out / "ppt_ready"}', flush=True)
        return result.returncode == 0
    except Exception:
        error_path=out/'AUTO_SUMMARY_ERRORS.log'
        with error_path.open('a', encoding='utf-8') as f:
            f.write(f'\n[{label}]\n{traceback.format_exc()}\n')
        print(f'[REPORT WARNING] {label}: see {error_path}', flush=True)
        return False

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',choices=['B','E','F'],default=['B','E','F'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,77,123,2026,999])
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--episodes',type=int,default=4000)
    p.add_argument('--max-hours-per-run',type=float,default=2.)
    p.add_argument('--eval-every',type=int,default=1000)
    p.add_argument('--torch-threads',type=int,default=1)
    p.add_argument('--out',type=Path,default=ROOT/'results_exp2_parallel')
    args,extra=p.parse_known_args()
    if extra and extra[0]=='--':extra=extra[1:]
    if args.workers<1:p.error('Workers must be at least 1')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    items=[(m,s) for m in args.models for s in args.seeds]
    results=[];started=time.monotonic()
    with ThreadPoolExecutor(max_workers=min(args.workers,len(items))) as pool:
        futs={pool.submit(run,item,args,extra):item for item in items}
        for fut in as_completed(futs):
            m,s=futs[fut]
            try:result=fut.result()
            except Exception as e:
                result=dict(model=m,seed=s,exit_code=-99,status='launcher_exception',elapsed_sec=0,folder='',error=repr(e))
                (args.out/f'launcher_failure_{m}_{s}.txt').write_text(traceback.format_exc(),encoding='utf-8')
            results.append(result)
            write_csv(args.out/'execution_status.csv',sorted(results,key=lambda x:(x['model'],x['seed'])))
            print('[FINISHED]',m,s,'status',result['status'],flush=True)
            auto_summarize(args.out, f'{m}/{s} finished')
    (args.out/'launcher_summary.json').write_text(json.dumps(dict(elapsed_hours=(time.monotonic()-started)/3600,
          runs=results),indent=2,ensure_ascii=False),encoding='utf-8')
    auto_summarize(args.out, 'all runs finished')
    print('[ALL DONE] detailed results:',args.out,flush=True)
    if any(x['exit_code']!=0 for x in results):sys.exit(1)
if __name__=='__main__':main()
