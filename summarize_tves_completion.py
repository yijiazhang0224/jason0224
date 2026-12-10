"""Recompute completed experiments; no model fitting or result-dependent selection.

All intervals resample exact-image connected components. Accuracy and POPE
F1 use paired cluster label swaps, with one documented Holm family.
"""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import os
import random
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent/'TVES_Research_Data'
OUT=ROOT/'outputs/TVES_Editorial_Completion'
ANALYSIS=OUT/'analysis'
B=10000
P=50000
SEED=20261208
STUDIES={
 'scienceqa2017_complete_ablations':2017,
 'scienceqa_validation_sensitivity':300,
 'mmbench1000_matched':1000,
 'pope1000_matched':1000,
 'mmmu900_matched':900,
 'scienceqa_independent':275,
 'mmbench_v11_independent':940,
 'pope_independent':5076,
 'factorial_initial_checkpoint':275,
 **{f'factorial_{x}':275 for x in ['prior_full','prior_pruned','new_full','new_pruned']}}
DEFAULT=dict(min_ratio=.05,max_ratio=.25,step_ratio=.02,saturation_eps=.002,
 saturation_patience=2,sufficiency_target=.82,diverse_seed_ratio=.05)

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def csv_write(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})

def clusters(rows):
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,row in enumerate(rows):
        for h in row.get('image_sha256',[]):
            if h in seen:
                a,b=root(i),root(seen[h]);parent[a]=b
            else:seen[h]=i
    roots=[root(i) for i in range(len(rows))]
    mapping={v:i for i,v in enumerate(sorted(set(roots)))}
    return np.array([mapping[v] for v in roots],dtype=int)

def grouped(values,groups):
    values=np.asarray(values,dtype=float)
    result=np.zeros((int(groups.max())+1,*values.shape[1:]),dtype=float)
    np.add.at(result,groups,values)
    return result

def boot_means(values,groups,seed=SEED):
    values=np.asarray(values,dtype=float)
    if values.ndim==1:values=values[:,None]
    sums=grouped(values,groups);sizes=np.bincount(groups);g=len(sizes)
    rng=np.random.default_rng(seed);output=[]
    for start in range(0,B,128):
        weights=rng.multinomial(g,np.full(g,1/g),size=min(128,B-start))
        output.append(weights@sums/(weights@sizes)[:,None])
    return np.concatenate(output)

def f1_from_counts(counts):
    counts=np.asarray(counts)
    den=2*counts[...,0]+counts[...,1]+counts[...,2]
    return np.divide(2*counts[...,0],den,out=np.zeros_like(den,dtype=float),where=den!=0)

def pope_counts(rows,arm):
    gt=np.array([str(r['target']).strip().lower() for r in rows])
    pred=np.array([r['results'][arm]['prediction'].strip().lower() for r in rows])
    # Official repository counts; invalid strings are separately disclosed.
    return np.column_stack(((gt=='yes')&(pred=='yes'),(gt=='no')&(pred=='yes'),(gt=='yes')&(pred=='no'))).astype(float)

def bootstrap_f1(counts,groups,seed=SEED):
    sums=grouped(counts,groups);g=len(sums);rng=np.random.default_rng(seed);out=[]
    for start in range(0,B,128):
        weights=rng.multinomial(g,np.full(g,1/g),size=min(128,B-start))
        out.append(f1_from_counts(weights@sums))
    return np.concatenate(out)

def permutation_accuracy(a,b,groups,seed=SEED):
    d=grouped(np.asarray(a)-np.asarray(b),groups)
    d=d[np.abs(d)>0]
    observed=abs(d.sum())
    if not len(d):return 1.
    rng=np.random.default_rng(seed);extreme=0
    for start in range(0,P,512):
        signs=rng.integers(0,2,(min(512,P-start),len(d)),dtype=np.int8)*2-1
        extreme+=int(np.count_nonzero(np.abs(signs@d)>=observed-1e-10))
    return (extreme+1)/(P+1)

def permutation_f1(a,b,groups,seed=SEED):
    aa=grouped(a,groups);bb=grouped(b,groups);diff=aa-bb
    diff=diff[np.any(diff!=0,axis=1)]
    if not len(diff):return 1.
    observed=abs(float(f1_from_counts(aa.sum(0))-f1_from_counts(bb.sum(0))))
    rng=np.random.default_rng(seed);extreme=0
    for start in range(0,P,512):
        swaps=rng.integers(0,2,(min(512,P-start),len(diff)),dtype=np.int8)@diff
        delta=np.abs(f1_from_counts(aa.sum(0)-swaps)-f1_from_counts(bb.sum(0)+swaps))
        extreme+=int(np.count_nonzero(delta>=observed-1e-12))
    return (extreme+1)/(P+1)

def ci(values,scale=100):return (np.percentile(values,[2.5,97.5])*scale).tolist()

def holm(items):
    order=sorted(range(len(items)),key=lambda i:items[i]['p_cluster_swap'])
    previous=0.
    for rank,i in enumerate(order):
        previous=max(previous,min(1.,(len(items)-rank)*items[i]['p_cluster_swap']))
        items[i]['p_holm']=previous
        items[i]['holm_family_size']=len(items)

def independent_score(row,result):
    pred=result['prediction'];target=str(row['target'])
    if row['task']=='scienceqa':return int(pred==target or len(pred)>=2 and pred[0].isupper() and pred[1]=='.' and pred[0]==target)
    if row['task']=='mmbench':return int(pred.strip()==target.strip())
    if row['task']=='pope':return int(pred.strip().lower()==target.strip().lower())
    return None  # Official MMMU evaluator checked separately against source docs.

def validate(rows,protocol):
    assert [r['doc_id'] for r in rows]==protocol['indices']
    expected_signature=protocol.get('signature')
    trace_count=0;nonmonotonic=0;reused=Counter();arms=protocol['arms']
    assert expected_signature==hashlib.sha256(json.dumps({k:v for k,v in protocol.items() if k!='signature'},sort_keys=True).encode()).hexdigest()
    for row in rows:
        assert row['protocol_signature']==expected_signature
        assert set(row['results'])==set(arms),(row['doc_id'],set(row['results'])^set(arms))
        assert row['full_input_tokens']>row['available_tokens']>0
        for name,result in row['results'].items():
            k=result['retained_tokens'];indices=result['selected_indices']
            assert k==len(indices)==len(set(indices)) and min(indices)>=0 and max(indices)<row['available_tokens']
            assert result['correct'] in (0,1)
            check=independent_score(row,result)
            if check is not None:assert check==result['correct'],(row['doc_id'],name,'score')
            probs=result.get('option_probabilities')
            if 'output_sequence_nonpad_tokens' in result:assert result['output_sequence_nonpad_tokens']==result['generated_tokens']
            if probs is not None:assert len(probs)>=2 and abs(sum(probs)-1)<2e-6 and min(probs)>=0
            arm=arms[name]
            if 'match' in arm:assert k==row['results'][arm['match']]['retained_tokens']
            if arm.get('count'):assert k==arm['count']
            if arm['kind']=='full':assert k==row['available_tokens']
            if arm.get('fixed'):assert k==round(arm['kw']['max_ratio']*row['available_tokens'])
            if 'trace' not in result:continue
            trace_count+=1;kw={**DEFAULT,**arm.get('kw',{})}
            stable=0;previous_k=round(kw['diverse_seed_ratio']*row['available_tokens'])
            max_k=round(kw['max_ratio']*row['available_tokens']);step=max(1,round(kw['step_ratio']*row['available_tokens']))
            ag=kw.get('use_agreement_stop',True);resp=kw.get('use_response_stop',True)
            for t,x in enumerate(result['trace']):
                assert x['retained_tokens']==min(max_k,previous_k+step)
                if t==0:assert x['response_change'] is None
                else:
                    assert x['response_change'] is not None
                    stable=stable+1 if x['response_change']<kw['saturation_eps'] else 0
                    nonmonotonic+=int(x['sufficiency']<result['trace'][t-1]['sufficiency'])
                assert x['stable_steps']==stable
                if 'selected_indices' in x:
                    assert len(x['selected_indices'])==x['retained_tokens']
                    if t:assert x['selected_indices'][:previous_k]==result['trace'][t-1]['selected_indices']
                eligible=(x['retained_tokens']>=round(kw['min_ratio']*row['available_tokens']) and (ag or resp)
                    and (not ag or x['sufficiency']>=kw['sufficiency_target']) and (not resp or stable>=kw['saturation_patience']))
                if eligible:assert t==len(result['trace'])-1,(row['doc_id'],name,'late stop')
                previous_k=x['retained_tokens']
            assert result['pre_fallback_tokens']==result['trace'][-1]['retained_tokens']
            if not result.get('used_insufficient_fallback'):assert k==previous_k
            if result.get('stopped_by_saturation'):assert eligible
            else:assert previous_k==max_k
        if 'fixed144' in row['results']:
            c=row['results']['C'];trajectory=row['results']['fixed144']['trace']
            prefix=next(t for t in trajectory if t['retained_tokens']==c['retained_tokens'])
            assert prefix['selected_indices']==c['selected_indices']
            later=[t for t in trajectory if t['retained_tokens']>c['retained_tokens']]
            for step in (1,2):
                a=row['results'][f'after_stop{step}']
                assert a['counterfactual_available']==(len(later)>=step)
                if len(later)>=step:assert a['selected_indices']==later[step-1]['selected_indices']
        reused.update(row.get('reused_modes',[]))
    groups=clusters(rows)
    if protocol['study'] in ('independent','factorial'):
        frozen=json.loads((OUT/'frozen_data_inventory.json').read_text(encoding='utf8'))
        key='mmbench_v11' if protocol['task']=='mmbench' and protocol['split']=='v11' else protocol['task']
        assert protocol['indices']==frozen[key+'_independent_doc_ids']
        prior=set(json.loads((OUT/'prior_exposure_image_hashes.json').read_text(encoding='utf8')))
        assert not prior.intersection(h for r in rows for h in r['image_sha256'])
    return dict(n=len(rows),image_clusters=int(groups.max()+1),trace_count=trace_count,
        nonmonotonic_sufficiency_transitions=nonmonotonic,reused_mode_records=dict(reused),
        checked=['complete ordered question IDs','protocol signatures','unique in-range retained indices','paired matched counts',
                 'independent SQA/MMBench/POPE rescoring','probability normalization','fixed-budget counts',
                 'increment schedule','stability counters','first eligible stopping step','counterfactual prefixes'])

def verify_mmmu(rows):
    # Load the actual official parser source without importing the GPU model.
    from datasets import Dataset
    source=ROOT/'outputs/divprune-local-repro/lmms_eval/tasks/mmmu/utils.py'
    tree=ast.parse(source.read_text(encoding='utf8'))
    tree.body=[node for node in tree.body if not isinstance(node,ast.ImportFrom) or not (node.module or '').startswith('lmms_eval')]
    ns={'__name__':'official_mmmu_verification'};exec(compile(tree,str(source),'exec'),ns)
    files=list((ROOT/'work/hf-cache/datasets/lmms-lab___mmmu').rglob('mmmu-validation.arrow'))
    if len(files)==1:
        dataset=Dataset.from_file(str(files[0]))
    else:
        assert not files,files
        # Official scoring consumes metadata only. The verified portable
        # records avoid requiring the original Arrow cache to recompute it.
        manifest=json.loads((OUT/'repro_inputs/mmmu_validation/manifest.json').read_text(encoding='utf8'))
        dataset={r['doc_id']:r['fields'] for r in manifest['records']}
    counts=Counter();parsed_records=[]
    original_choice=random.choice;used=[False];fallback=Counter()
    def tracked_choice(items):used[0]=True;return original_choice(items)
    random.choice=tracked_choice
    try:
        for row in rows:
            doc=dataset[row['doc_id']]
            for name,result in row['results'].items():
                random.seed(SEED+row['doc_id']);used[0]=False
                parsed=ns['mmmu_process_results'](doc,[result['prediction']])['mmmu_acc']
                correct=int(ns['evaluate_mmmu']([parsed])[1]['acc'])
                assert correct==result['correct'],(row['doc_id'],name,'official MMMU rescore')
                counts[name]+=correct;fallback[name]+=int(used[0])
                parsed_records.append(dict(doc_id=row['doc_id'],arm=name,**parsed,correct=correct,official_random_fallback=used[0]))
    finally:random.choice=original_choice
    write_json(ANALYSIS/'mmmu_official_rescoring.json',dict(source_sha256=sha(source),correct_counts=dict(counts),official_random_fallback_counts=dict(fallback),n=len(rows)))
    csv_write(ANALYSIS/'mmmu_official_parsed_predictions.csv',parsed_records)

def metrics(rows,arms,groups):
    correct=np.array([[r['results'][a]['correct'] for a in arms] for r in rows])
    boots=boot_means(correct,groups)
    output={}
    for j,a in enumerate(arms):
        items=[r['results'][a] for r in rows];tokens=np.array([x['retained_tokens'] for x in items]);available=np.array([r['available_tokens'] for r in rows])
        values=dict(n=len(rows),correct=int(correct[:,j].sum()),accuracy_pct=float(correct[:,j].mean()*100),accuracy_ci95_pct=ci(boots[:,j]),
            mean_tokens=float(tokens.mean()),mean_retained_ratio_pct=float((tokens/available).mean()*100),
            token_reduction_pct=float((1-tokens/available).mean()*100),min_tokens=int(tokens.min()),max_tokens=int(tokens.max()),
            token_quantiles=dict(zip(['p0','p5','p25','p50','p75','p95','p100'],np.percentile(tokens,[0,5,25,50,75,95,100],method='inverted_cdf').astype(int).tolist())),
            token_histogram=dict(sorted(Counter(map(int,tokens)).items())),stopping_reasons=dict(Counter(x['stopping_reason'] for x in items)),
            mean_output_sequence_nonpad_tokens=float(np.mean([x['generated_tokens'] for x in items])))
        if rows[0]['task']=='pope':
            counts=pope_counts(rows,a);tp,fp,fn=counts.sum(0);f1=float(f1_from_counts(counts.sum(0)))
            invalid=sum(x['prediction'].strip().lower() not in ('yes','no') for x in items)
            values.update(pope_tp=int(tp),pope_fp=int(fp),pope_fn=int(fn),pope_f1_pct=f1*100,
                pope_precision_pct=float(100*tp/(tp+fp)) if tp+fp else 0.,pope_recall_pct=float(100*tp/(tp+fn)) if tp+fn else 0.,
                pope_f1_ci95_pct=ci(bootstrap_f1(counts,groups)),invalid_binary_answers=invalid)
        output[a]=values
    return output,correct,boots

def compare(study,rows,a,b,groups,boots,arms,metric='accuracy',primary=False):
    aa=np.array([r['results'][a]['correct'] for r in rows]);bb=np.array([r['results'][b]['correct'] for r in rows])
    if metric=='accuracy':
        va,vb=aa.mean(),bb.mean();delta_boot=boots[:,arms.index(a)]-boots[:,arms.index(b)]
        p=permutation_accuracy(aa,bb,groups)
    else:
        ac,bc=pope_counts(rows,a),pope_counts(rows,b)
        va,vb=float(f1_from_counts(ac.sum(0))),float(f1_from_counts(bc.sum(0)))
        delta_boot=bootstrap_f1(ac,groups)-bootstrap_f1(bc,groups)
        p=permutation_f1(ac,bc,groups)
    return dict(study=study,contrast=f'{a}_vs_{b}',metric=metric,n=len(rows),image_clusters=int(groups.max()+1),
        candidate=a,reference=b,candidate_pct=100*float(va),reference_pct=100*float(vb),delta_pp=100*float(va-vb),
        relative_change_pct=100*float(va/vb-1) if vb else None,ci95_pp=ci(delta_boot),p_cluster_swap=p,
        wins=int(np.sum((aa==1)&(bb==0))),losses=int(np.sum((aa==0)&(bb==1))),primary=primary)

def js(p,q):
    p=np.asarray(p,dtype=float);q=np.asarray(q,dtype=float);m=(p+q)/2
    return float((np.sum(p*np.log(np.maximum(p,1e-30)/np.maximum(m,1e-30)))+np.sum(q*np.log(np.maximum(q,1e-30)/np.maximum(m,1e-30))))/2)

def safe_spearman(x,y):
    if len(set(x))<2 or len(set(y))<2:return dict(rho=None,p=None)
    result=spearmanr(x,y)
    return dict(rho=float(result.statistic),p=float(result.pvalue))

def decoder_diagnostics(rows):
    records=[]
    for r in rows:
        c=r['results']['C'];full=r['results']['full']
        entry=dict(doc_id=r['doc_id'],retained_tokens=c['retained_tokens'],sufficiency=c['sufficiency_score'],
            last_feature_response_change=c.get('last_response_change'),stopping_reason=c['stopping_reason'],
            correct=c['correct'],full_correct=full['correct'],decoder_js_to_full=js(c['option_probabilities'],full['option_probabilities']),
            next_token_agrees_full=int(c['next_token_id']==full['next_token_id']),
            option_argmax_agrees_full=int(np.argmax(c['option_probabilities'])==np.argmax(full['option_probabilities'])),
            answer_agrees_full=int(c['prediction']==full['prediction']))
        for step in (1,2):
            x=r['results'][f'after_stop{step}'];ok=x['counterfactual_available']
            entry.update({f'after{step}_available':ok,f'after{step}_tokens':x['retained_tokens'],
                f'after{step}_answer_changed':int(x['prediction']!=c['prediction']) if ok else None,
                f'after{step}_delta_correct':x['correct']-c['correct'] if ok else None,
                f'after{step}_decoder_js':js(x['option_probabilities'],c['option_probabilities']) if ok else None})
        records.append(entry)
    summary=dict(n=len(rows),conditional_option_probability_scope='first generated step, renormalized over valid answer letters; not the full sequence distribution',
        mean_decoder_js_to_full=float(np.mean([r['decoder_js_to_full'] for r in records])),
        first_token_agreement_pct=100*float(np.mean([r['next_token_agrees_full'] for r in records])),
        answer_agreement_pct=100*float(np.mean([r['answer_agrees_full'] for r in records])),
        sufficiency_vs_decoder_js=safe_spearman([r['sufficiency'] for r in records],[r['decoder_js_to_full'] for r in records]),
        sufficiency_vs_correctness=safe_spearman([r['sufficiency'] for r in records],[r['correct'] for r in records]),
        feature_change_vs_decoder_js=safe_spearman([r['last_feature_response_change'] for r in records],[r['decoder_js_to_full'] for r in records]),
        below_agreement_threshold=sum(r['sufficiency']<.82 for r in records),
        at_structural_floor65=sum(r['retained_tokens']==65 for r in records),
        by_stopping_reason={})
    for reason in sorted(set(r['stopping_reason'] for r in records)):
        group=[r for r in records if r['stopping_reason']==reason]
        summary['by_stopping_reason'][reason]=dict(n=len(group),accuracy_pct=100*np.mean([r['correct'] for r in group]),
            mean_tokens=float(np.mean([r['retained_tokens'] for r in group])))
    expansions=[]
    for step in (1,2):
        subset=[(row,diag) for row,diag in zip(rows,records) if diag[f'after{step}_available']]
        rr=[pair[0] for pair in subset];dd=[pair[1] for pair in subset];g=clusters(rr)
        difference=np.array([d[f'after{step}_delta_correct'] for d in dd])
        expansions.append(dict(step=step,n=len(rr),excluded_unavailable=len(rows)-len(rr),
            answer_change_pct=100*float(np.mean([d[f'after{step}_answer_changed'] for d in dd])),
            gained_correct=int(np.sum(difference==1)),lost_correct=int(np.sum(difference==-1)),
            delta_accuracy_pp=100*float(difference.mean()),ci95_pp=ci(boot_means(difference,g)[:,0]),
            p_cluster_swap=permutation_accuracy(difference,np.zeros_like(difference),g),
            mean_decoder_js=float(np.mean([d[f'after{step}_decoder_js'] for d in dd]))))
    summary['post_stop_expansions']=expansions
    return summary,records

def summarize_timing(name,rows):
    protocol=json.loads((OUT/f'{name}.protocol.json').read_text(encoding='utf8'))
    expected=[(rep,i) for rep in range(protocol['repeats']) for i in range(protocol['n'])]
    assert [(r['repeat'],r['doc_id']) for r in rows]==expected
    arms=protocol['modes'];n=protocol['n'];reps=protocol['repeats']
    values=np.array([[[rows[rep*n+i]['results'][a]['latency_ms'] for a in arms] for rep in range(reps)] for i in range(n)])
    assert np.isfinite(values).all() and np.min(values)>0
    qmeans=values.mean(1);boots=boot_means(qmeans,np.arange(n))
    source_name='mmbench1000_matched' if protocol['task']=='mmbench' else 'scienceqa2017_complete_ablations'
    source_path=OUT/f'{source_name}.jsonl'
    assert sha(source_path)==protocol['budget_source_sha256']
    accuracy={r['doc_id']:r for r in [json.loads(s) for s in source_path.read_text(encoding='utf8').splitlines()]}
    result={}
    for j,a in enumerate(arms):
        items=[r['results'][a] for r in rows]
        repeat_means=values[:,:,j].mean(0)
        result[a]=dict(mean_latency_ms=float(values[:,:,j].mean()),mean_ci95_ms=ci(boots[:,j],1),
            repeat_mean_ms=repeat_means.tolist(),repeat_mean_sd_ms=float(repeat_means.std(ddof=1)),
            median_latency_ms=float(np.median(values[:,:,j])),p95_latency_ms=float(np.percentile(values[:,:,j],95)),
            mean_tokens=float(np.mean([x['retained_tokens'] for x in items])),
            mean_peak_allocated_mb=float(np.mean([x['peak_allocated_mb'] for x in items])),
            max_peak_allocated_mb=float(max(x['peak_allocated_mb'] for x in items)),
            mean_peak_reserved_mb=float(np.mean([x['peak_reserved_mb'] for x in items])),
            correct=int(sum(x['correct'] for x in items)),n_inferences=len(items),
            prediction_matches_accuracy_run=sum(r['results'][a]['prediction']==accuracy[r['doc_id']]['results'][a]['prediction'] for r in rows),
            correctness_matches_accuracy_run=sum(r['results'][a]['correct']==accuracy[r['doc_id']]['results'][a]['correct'] for r in rows),
            budget_matches_accuracy_run=sum(r['results'][a]['retained_tokens']==accuracy[r['doc_id']]['results'][a]['retained_tokens'] for r in rows),
            repeat_accuracy_pct=[100*float(np.mean([rows[rep*n+i]['results'][a]['correct'] for i in range(n)])) for rep in range(reps)])
        assert result[a]['budget_matches_accuracy_run']==len(rows)
    comparisons=[]
    for a,b in [('C','full'),('C','div56'),('C','matched')]+([('C_probe','matched_probe'),('C_probe','C')] if 'C_probe' in arms else []):
        ia,ib=arms.index(a),arms.index(b)
        ratio=float(qmeans[:,ia].mean()/qmeans[:,ib].mean())
        rb=boots[:,ia]/boots[:,ib]
        comparisons.append(dict(contrast=f'{a}_vs_{b}',latency_ratio=ratio,relative_latency_change_pct=100*(ratio-1),
            ratio_ci95=ci(rb,1),speedup=float(1/ratio),speedup_ci95=ci(1/rb,1),
            mean_difference_ms=float((qmeans[:,ia]-qmeans[:,ib]).mean()),difference_ci95_ms=ci(boots[:,ia]-boots[:,ib],1)))
    return dict(protocol=protocol,metrics=result,comparisons=comparisons,unit='question, preserving its three repeated measurements')

def summarize_factorial(studies):
    cells=['prior_full','prior_pruned','new_full','new_pruned']
    if not all('factorial_'+c in studies for c in cells) or 'factorial_initial_checkpoint' not in studies:return None
    supervision=json.loads((OUT/'factorial_supervision_audit.json').read_text(encoding='utf8'))
    for name,record in supervision.items():
        assert record['presentations']==record['unique_training_examples']==1000
        assert record['fully_masked']==record['target_mismatches']==record['truncated']==0
    raw={c:[json.loads(s) for s in (OUT/f'factorial_{c}.jsonl').read_text(encoding='utf8').splitlines()] for c in ['initial_checkpoint',*cells]}
    anchor=raw['initial_checkpoint']
    for cell,rr in raw.items():
        assert [(r['doc_id'],r['question_sha256'],r['image_sha256']) for r in rr]==[(r['doc_id'],r['question_sha256'],r['image_sha256']) for r in anchor]
    groups=clusters(anchor);arms=['full','div56','C','matched','div80'];effects=[];initializations={};training={}
    project=ROOT/'outputs/divprune-local-repro'
    for cell in cells:
        record=json.loads((OUT/f'factorial_{cell}_initialization.json').read_text(encoding='utf8'))
        assert record['seed_before_model_and_adapter_creation']==SEED
        assert record['trainable_parameter_counts']['lora']>0 and record['trainable_parameter_counts']['multimodal_projector']>0
        assert record['trainable_parameter_counts'].get('other',0)==0
        initializations[cell]=record
        folder=project/f'checkpoints/editorial-factorial-{cell}'
        state=json.loads((folder/'checkpoint-125/trainer_state.json').read_text(encoding='utf8'))
        assert state['global_step']==125
        losses=[x['loss'] for x in state['log_history'] if 'loss' in x]
        assert len(losses)>=20 and np.isfinite(losses).all()
        assert any(x>0 for x in losses)
        training[cell]=dict(global_step=125,last_logged_loss=float(losses[-1]),first_logged_loss=float(losses[0]),
            trainable_parameter_counts=record['trainable_parameter_counts'],initial_state_sha256=record['trainable_initial_state_sha256'],
            saved_files={str(p.relative_to(folder)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.glob('*') if p.is_file()})
        trace_path=OUT/f'factorial_{cell}_training_trace.jsonl'
        trace=[json.loads(s) for s in trace_path.read_text(encoding='utf8').splitlines()]
        selected=[]
        for step in range(125):
            step_records=[r for r in trace if r['global_step']==step]
            assert len(step_records)>=8,(cell,step,'missing training microbatches')
            chosen=step_records[-8:];assert len({r['attempt'] for r in chosen})==1
            selected.extend(chosen)
        assert len(selected)==1000
        assert all(r['available_tokens']==576 and r['supervised_tokens']==2 and r['supervised_values_preserved'] for r in selected)
        if cell.endswith('pruned'):
            assert all(0<r['retained_tokens']<=144 and r['conditioning']['supervised_tokens_in_conditioner']==0 and r['conditioning']['excluded_supervised_tokens']==2 for r in selected)
        else:assert all(r['retained_tokens']==576 and r['conditioning'] is None for r in selected)
        import torch
        if (folder/'adapter_model.safetensors').exists():
            from safetensors.torch import load_file
            adapter=load_file(str(folder/'adapter_model.safetensors'),device='cpu')
        else:adapter=torch.load(folder/'adapter_model.bin',map_location='cpu',weights_only=True)
        assert all(bool(torch.isfinite(v).all()) for v in adapter.values()),(cell,'nonfinite adapter weights')
        b_values=[v for k,v in adapter.items() if '.lora_B.' in k]
        assert b_values and any(bool((v!=0).any()) for v in b_values),(cell,'LoRA B matrices stayed at zero')
        nonlora=torch.load(folder/'non_lora_trainables.bin',map_location='cpu',weights_only=True)
        assert all(bool(torch.isfinite(v).all()) for v in nonlora.values()),(cell,'nonfinite saved non-LoRA weights')
        projector={k.split('mm_projector.',1)[1]:v for k,v in nonlora.items() if 'mm_projector.' in k}
        ph=hashlib.sha256()
        for name in record['actual_trainable_parameter_names']:
            if 'mm_projector.' in name:
                suffix=name.split('mm_projector.',1)[1];ph.update(suffix.encode());ph.update(projector[suffix].float().numpy().tobytes())
        training[cell].update(verified_microbatches=1000,mean_training_visual_tokens=float(np.mean([r['retained_tokens'] for r in selected])),
            min_training_visual_tokens=min(r['retained_tokens'] for r in selected),max_training_visual_tokens=max(r['retained_tokens'] for r in selected),
            supervised_answer_positions_seen_by_selector=0,lora_B_nonzero_after_training=True,
            all_saved_trainable_tensors_finite=True,
            projector_changed_from_initial=ph.hexdigest()!=record['initial_projector_state_sha256'],
            final_projector_state_sha256=ph.hexdigest(),training_trace_sha256=sha(trace_path))
        del adapter,nonlora,projector,b_values
    assert len({r['initial_lora_sha256'] for r in initializations.values()})==1
    assert len({r['trainable_initial_state_sha256'] for r in initializations.values()})==1
    for arm in arms:
        values=np.array([[r['results'][arm]['correct'] for r in raw[cell]] for cell in ['initial_checkpoint',*cells]]).T
        boots=boot_means(values,groups)
        contrasts={
            'data_effect_average_over_training_input':np.array([0,-.5,-.5,.5,.5]),
            'pruned_training_effect_average_over_data':np.array([0,-.5,.5,-.5,.5]),
            'data_by_pruned_training_interaction':np.array([0,1,-1,-1,1]),
            **{cell+'_vs_initial':np.array([-1,*[int(c==cell) for c in cells]]) for cell in cells}}
        for name,weights in contrasts.items():
            perq=values@weights;boot=boots@weights
            effects.append(dict(inference_arm=arm,contrast=name,delta_pp=100*float(perq.mean()),ci95_pp=ci(boot),
                p_cluster_swap=permutation_accuracy(perq,np.zeros_like(perq),groups),n=len(anchor)))
    return dict(n=len(anchor),image_clusters=int(groups.max()+1),cells=cells,training=training,effects=effects,
        training_seed_count=1,scope='Paired evaluation uncertainty conditional on these trained checkpoints; not uncertainty over training seeds.',
        primary_inference_controls=['full','div80'],
        trainable_components='LoRA modules and multimodal projector; common initialization verified before optimization',
        training_examples_per_cell=1000,unique_training_examples_per_cell=1000,supervision_audit_verified=True,
        protocol_sha256=sha(OUT/'factorial_training_protocol.json'),amendment='factorial_protocol_amendment.json')

def main(args):
    ANALYSIS.mkdir(parents=True,exist_ok=True)
    if not args.allow_partial:
        status=json.loads((OUT/'job_status.json').read_text(encoding='utf-8-sig'))
        assert status['state']=='experiments_finished',status
        filters=json.loads((OUT/'independent_filter_audit.json').read_text(encoding='utf8'))
        assert filters['full_candidate_scan_reproduces_all_frozen_ids']
        assert filters['corrected_inventory_sha256']==sha(OUT/'frozen_data_inventory.json')
    studies={};primary=[];secondary=[];metric_rows=[];validation={}
    for name,expected in STUDIES.items():
        path=OUT/f'{name}.jsonl'
        if not path.exists():
            if args.allow_partial:continue
            raise FileNotFoundError(path)
        raw=[json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]
        if len(raw)!=expected:
            if args.allow_partial:continue
            raise AssertionError((name,len(raw),expected))
        digest=sha(path);cache=ANALYSIS/f'{name}.summary.json'
        if cache.exists() and not args.recompute and json.loads(cache.read_text(encoding='utf8'))['source_sha256']==digest and json.loads(cache.read_text(encoding='utf8')).get('analysis_source_sha256')==sha(Path(__file__)):
            study=json.loads(cache.read_text(encoding='utf8'));studies[name]=study
            primary.extend(study['primary']);secondary.extend(study['secondary']);validation[name]=study['validation']
        else:
            print('Validating and analyzing',name,flush=True)
            protocol=json.loads(path.with_suffix('.protocol.json').read_text(encoding='utf8'))
            v=validate(raw,protocol);arms=list(protocol['arms']);groups=clusters(raw)
            if protocol['task']=='mmmu':verify_mmmu(raw);v['checked'].append('official MMMU parser independently rerun')
            m,c,b=metrics(raw,arms,groups);pp=[];ss=[]
            if name not in ('scienceqa_validation_sensitivity',) and not name.startswith('factorial_'):
                pp.append(compare(name,raw,'C','matched',groups,b,arms,primary=True))
                if raw[0]['task']=='pope':pp.append(compare(name,raw,'C','matched',groups,b,arms,'pope_f1',True))
                if 'C_probe' in arms:ss.append(compare(name,raw,'C_probe','matched_probe',groups,b,arms))
                if 'div56' in arms:ss.append(compare(name,raw,'C','div56',groups,b,arms))
            if name=='scienceqa2017_complete_ablations':
                for a,base in [('B','A'),('C','B'),('C','relevance_seed'),('C','no_diversity_all'),('C','no_agreement'),('C','no_response')]:
                    pp.append(compare(name,raw,a,base,groups,b,arms,primary=True))
                fixed=[]
                for k in (65,80,96,128,144):fixed.append(compare(name,raw,f'fixed{k}',f'div{k}',groups,b,arms))
                holm(fixed);ss.extend(fixed)
                ds,dr=decoder_diagnostics(raw)
                write_json(ANALYSIS/'decoder_diagnostics.json',ds);csv_write(ANALYSIS/'decoder_per_question.csv',dr)
            study=dict(source_sha256=digest,analysis_source_sha256=sha(Path(__file__)),protocol=protocol,validation=v,metrics=m,primary=pp,secondary=ss,
                output_token_counter_definition='Legacy raw generated_tokens counts non-padding tokens in the returned sequence; it can include an initial BOS and excludes EOS when EOS is used for padding. It is not used for timing or token-budget claims.')
            write_json(cache,study);studies[name]=study;primary.extend(pp);secondary.extend(ss);validation[name]=v
        for arm,m in studies[name]['metrics'].items():metric_rows.append(dict(study=name,arm=arm,**m))
    if len(primary)==15:holm(primary)
    else:assert args.allow_partial,('primary contrast count',len(primary))
    timings={}
    for task in ['scienceqa','mmbench']:
        name=task+'_timing_repeated';path=OUT/f'{name}.jsonl'
        if path.exists():
            rr=[json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]
            if len(rr)==384:timings[task]=summarize_timing(name,rr)
            elif not args.allow_partial:raise AssertionError((name,len(rr)))
        elif not args.allow_partial:raise FileNotFoundError(path)
    write_json(ANALYSIS/'all_studies.json',studies);write_json(ANALYSIS/'primary_contrasts.json',primary)
    write_json(ANALYSIS/'secondary_contrasts.json',secondary);write_json(ANALYSIS/'timing_summary.json',timings)
    write_json(ANALYSIS/'validation.json',validation)
    csv_write(ANALYSIS/'all_metrics.csv',metric_rows);csv_write(ANALYSIS/'primary_contrasts.csv',primary)
    csv_write(ANALYSIS/'secondary_contrasts.csv',secondary)
    csv_write(ANALYSIS/'timing_metrics.csv',[dict(task=t,arm=a,**m) for t,v in timings.items() for a,m in v['metrics'].items()])
    csv_write(ANALYSIS/'timing_comparisons.csv',[dict(task=t,**c) for t,v in timings.items() for c in v['comparisons']])
    factorial=summarize_factorial(studies)
    if factorial:
        write_json(ANALYSIS/'factorial_summary.json',factorial);csv_write(ANALYSIS/'factorial_effects.csv',factorial['effects'])
    write_json(ANALYSIS/'analysis_status.json',dict(complete=not args.allow_partial,studies=len(studies),expected_studies=len(STUDIES),
        primary_contrasts=len(primary),bootstrap_repetitions=B,cluster_swaps=P,seed=SEED,
        source_code_sha256=sha(Path(__file__))))
    print('Analysis complete for',len(studies),'studies',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--allow-partial',action='store_true');parser.add_argument('--recompute',action='store_true')
    main(parser.parse_args())
