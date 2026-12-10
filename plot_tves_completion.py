"""Publication figures from independently recomputed, completed experiments."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch

ROOT=Path(__file__).resolve().parent/'TVES_Research_Data'
OUT=ROOT/'outputs/TVES_Editorial_Completion'
AN=OUT/'analysis';FIG=OUT/'publication_figures'
BLUE='#0072B2';ORANGE='#D55E00';GREEN='#009E73';GRAY='#777777'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
 'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','axes.unicode_minus':False})
LABEL={'full':'Full vision','div56':'DivPrune (9.8%)','C':'TVES','matched':'DivPrune (matched)',
 'A':'A: relevance','B':'B: relevance + diversity','relevance_seed':'Relevance seed',
 'no_diversity_all':'No diversity','no_agreement':'No agreement stop','no_response':'No stability stop',
 'C_probe':'TVES + probe','matched_probe':'DivPrune (probe-matched)',
 'after_stop1':'One post-stop expansion','after_stop2':'Two post-stop expansions'}
for k in (65,80,96,128,144):LABEL.update({f'div{k}':f'DivPrune-{k}',f'fixed{k}':f'TVES fixed-{k}'})

def load(name):return json.loads((AN/name).read_text(encoding='utf8'))
def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(FIG/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)

def decorate(ax,axis='y'):ax.grid(axis=axis,alpha=.2,linewidth=.5);ax.set_axisbelow(True)
def panel(ax,label,title):ax.set_title(f'({label}) {title}',loc='left',pad=8)
def interval(ax,x,point,bounds,color=BLUE,**kw):
    ax.errorbar(x,point,yerr=[[max(0,point-bounds[0])],[max(0,bounds[1]-point)]],fmt='o',color=color,capsize=3,markersize=4,**kw)

def method():
    fig,ax=plt.subplots(figsize=(6.5,3.8));ax.set_xlim(0,10);ax.set_ylim(-.7,5.2);ax.axis('off')
    fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.99)
    boxes=[(.1,3.8,2.15,1.,'Image and question\nVisual / text\nembeddings'),(2.7,3.8,2.15,1.,'Full visual reference\nTask-conditioned\npooling'),
      (5.3,3.8,2.15,1.,'Diverse initialization\n29 visual tokens'),(5.3,1.95,2.15,1.1,'Expand the retained set\nRelevance + diversity\n+ reference residual'),
      (2.5,.2,2.65,1.2,'Joint stopping checks\nFeature agreement ≥ τ\nH consecutive changes < ε'),
      (6.6,.2,2.85,1.2,'Retained visual sequence\nRestore spatial order\nOne decoder generation')]
    for x,y,w,h,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.07',linewidth=.8,edgecolor=BLUE,facecolor='#F3F8FB'))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8.5)
    def arrow(p,q,text=None,at=None):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=9,linewidth=.85,color='#333333'))
        if text:ax.text(*at,text,fontsize=8,ha='center',va='center')
    arrow((2.32,4.3),(2.63,4.3));arrow((4.92,4.3),(5.23,4.3));arrow((6.37,3.73),(6.37,3.12))
    arrow((5.23,2.45),(3.82,1.48));arrow((5.23,.8),(6.52,.8),'Joint stop\nor ceiling',(5.85,1.25))
    arrow((3.3,1.47),(5.22,2.8),'Continue',(3.7,2.35))
    ax.text(.1,-.55,'Default single-image grid: 29 seed + 12 per step; 65–144 retained tokens.\nFeature agreement and response stability are representation-level proxies.',fontsize=8.1,ha='left',va='bottom')
    save(fig,'Figure_1_Method_Overview')

def budget(study):
    m=study['metrics'];ks=[65,80,96,128,144]
    fig,axes=plt.subplots(1,2,figsize=(6.5,2.8),gridspec_kw={'width_ratios':[1.15,1]})
    ax=axes[0]
    for prefix,label,color,marker in [('div','DivPrune',BLUE,'o'),('fixed','TVES, fixed count',ORANGE,'s')]:
        points=[56,*ks] if prefix=='div' else ks
        ax.plot(points,[m[f'{prefix}{k}']['accuracy_pct'] for k in points],marker=marker,color=color,label=label,linewidth=1.2,markersize=4)
    ax.scatter(m['C']['mean_tokens'],m['C']['accuracy_pct'],marker='*',s=80,color=GREEN,label='TVES, adaptive',zorder=5)
    ax.axhline(m['full']['accuracy_pct'],color=GRAY,ls='--',lw=.9,label='Full vision')
    ax.set(xlabel='Retained visual tokens',ylabel='Exact match (%)',xticks=[56,*ks]);panel(ax,'a','Budget–accuracy curves');decorate(ax);ax.legend(loc='best',frameon=False,fontsize=8)
    ax=axes[1];fixed=[c for c in study['secondary'] if c['candidate'].startswith('fixed')]
    for j,c in enumerate(fixed):interval(ax,j,c['delta_pp'],c['ci95_pp'],ORANGE)
    ax.axhline(0,color=GRAY,ls='--',lw=.8);ax.set(xticks=range(5),xticklabels=ks,xlabel='Matched retained count',ylabel='TVES − DivPrune (pp)')
    panel(ax,'b','Paired accuracy differences');decorate(ax)
    fig.tight_layout(w_pad=1.5);save(fig,'Figure_2_Equal_Budget_Comparison')

def ablations(study):
    m=study['metrics'];arms=['A','B','C','relevance_seed','no_diversity_all','no_agreement','no_response'];y=np.arange(len(arms))
    fig,axes=plt.subplots(1,2,figsize=(6.5,3.4),sharey=True)
    ax=axes[0]
    for i,a in enumerate(arms):
        p=m[a]['accuracy_pct'];lo,hi=m[a]['accuracy_ci95_pct']
        ax.errorbar(p,i,xerr=[[p-lo],[hi-p]],fmt='o',color=GREEN if a=='C' else BLUE,capsize=2,ms=4)
    ax.set(yticks=y,yticklabels=[LABEL[a] for a in arms],xlabel='Exact match (%)');ax.invert_yaxis();panel(ax,'a','Component ablations');decorate(ax,'x')
    ax=axes[1];ax.barh(y,[m[a]['mean_tokens'] for a in arms],color=[GREEN if a=='C' else '#74A9CF' for a in arms],height=.55)
    ax.set(xlabel='Mean retained tokens');ax.axvline(65,color=GRAY,ls='--',lw=.8);panel(ax,'b','Visual budget');decorate(ax,'x')
    fig.tight_layout();save(fig,'Figure_4_Component_Ablations')

def proxy():
    import csv
    with (AN/'decoder_per_question.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    x=np.array([float(r['sufficiency']) for r in rows]);y=np.array([float(r['decoder_js_to_full']) for r in rows])
    summary=load('decoder_diagnostics.json')
    fig,axes=plt.subplots(1,2,figsize=(6.5,2.8))
    ax=axes[0];hb=ax.hexbin(x,y,gridsize=28,mincnt=1,cmap='Blues',linewidths=.15,bins='log');fig.colorbar(hb,ax=ax,label='Question count (log scale)',fraction=.047,pad=.03)
    ax.set(xlabel='Feature agreement at stopping',ylabel='Option JS to full vision (nats)');panel(ax,'a','Feature and decoder agreement')
    ax=axes[1];exp=summary['post_stop_expansions']
    for i,e in enumerate(exp):interval(ax,i,e['delta_accuracy_pp'],e['ci95_pp'],ORANGE)
    ax.axhline(0,color=GRAY,ls='--',lw=.8);ax.set(xticks=[0,1],xticklabels=['One step','Two steps'],ylabel='Post-stop accuracy change (pp)',xlabel='Additional expansion after stopping')
    panel(ax,'b','Decoder counterfactuals');decorate(ax);fig.tight_layout();save(fig,'Figure_5_Proxy_and_Decoder_Diagnostics')

def sensitivity(study):
    m=study['metrics'];base=m['C'];settings=[('tau','Agreement threshold',[.78,.82,.86]),('eps','Stability threshold',[.001,.002,.004]),
      ('patience','Patience',[1,2,3]),('step','Expansion ratio',[.01,.02,.04]),('ceiling','Maximum ratio',[.2,.25,.3]),
      ('seed','Initialization ratio',[.025,.05,.075]),('weight','Relevance weight',[.8,.9,.95])]
    fig,axes=plt.subplots(3,3,figsize=(6.5,5.7));handles=None
    for i,(prefix,title,values) in enumerate(settings):
        ax=axes.flat[i];items=[base if j==1 else m[f'{prefix}_{v}'] for j,v in enumerate(values)]
        line1=ax.plot(range(3),[x['accuracy_pct'] for x in items],color=BLUE,marker='o',lw=1,ms=3,label='Exact match')
        twin=ax.twinx();line2=twin.plot(range(3),[x['mean_tokens'] for x in items],color=ORANGE,marker='s',ls='--',lw=1,ms=3,label='Mean tokens')
        ax.set_xticks(range(3),[str(v) for v in values]);ax.set_title(title,fontsize=8.5,loc='left');ax.tick_params(labelsize=8)
        twin.tick_params(labelsize=8,colors=ORANGE);ax.tick_params(axis='y',colors=BLUE);decorate(ax)
        if i%3==0:ax.set_ylabel('Exact match (%)',fontsize=8)
        if i%3==2 or i==6:twin.set_ylabel('Mean tokens',fontsize=8,color=ORANGE)
        handles=line1+line2
    axes.flat[-2].axis('off');axes.flat[-1].axis('off')
    axes.flat[-1].legend(handles,[h.get_label() for h in handles],loc='center',frameon=False,fontsize=8)
    axes.flat[-2].text(.05,.55,'One parameter changed\nat a time.\nPreviously exposed\nvalidation slice.\nNo score-based selection.',transform=axes.flat[-2].transAxes,fontsize=8,va='center')
    fig.tight_layout(w_pad=.7,h_pad=1.1);save(fig,'Figure_6_Parameter_Sensitivity')

def efficacy(studies,primary):
    names=['scienceqa2017_complete_ablations','mmbench1000_matched','pope1000_matched','mmmu900_matched',
           'scienceqa_independent','mmbench_v11_independent','pope_independent']
    labels=['ScienceQA test (2,017)','MMBench dev (1,000)','POPE slice (1,000)','MMMU val (900)',
            'ScienceQA filtered (275)','MMBench V1.1 filtered (940)','POPE filtered (5,076)']
    fig,axes=plt.subplots(1,2,figsize=(6.5,3.3),sharey=True)
    for j,(name,label) in enumerate(zip(names,labels)):
        c=next(x for x in primary if x['study']==name and x['metric']=='accuracy' and x['contrast']=='C_vs_matched')
        lo,hi=c['ci95_pp'];p=c['delta_pp'];axes[0].errorbar(p,j,xerr=[[max(0,p-lo)],[max(0,hi-p)]],fmt='o',color=GREEN if j>3 else BLUE,capsize=3,ms=4)
        m=studies[name]['metrics'];axes[1].plot(m['C']['mean_retained_ratio_pct'],j,'o',color=GREEN if j>3 else BLUE,ms=4)
    axes[0].set(yticks=range(7),yticklabels=labels,xlabel='TVES − matched DivPrune (pp)');axes[0].invert_yaxis();axes[0].axvline(0,color=GRAY,ls='--',lw=.8)
    axes[1].set(xlabel='Mean retained visual tokens (%)',xlim=(0,25),xticks=[0,5,10,15,20,25])
    panel(axes[0],'a','Equal-count accuracy');panel(axes[1],'b','Feature-only TVES budget')
    for ax in axes:decorate(ax,'x')
    fig.tight_layout(w_pad=1.1);save(fig,'Figure_3_Cross_Task_and_Independent_Evaluation')

def timing(summary):
    fig,axes=plt.subplots(1,2,figsize=(6.5,3.2),sharex=True)
    for ax,task,title in zip(axes,['scienceqa','mmbench'],['ScienceQA-IMG','MMBench']):
        m=summary[task]['metrics'];arms=['full','div56','C','matched']+(['C_probe','matched_probe'] if task=='mmbench' else [])
        y=np.arange(len(arms));means=[m[a]['mean_latency_ms'] for a in arms]
        lo=[v-m[a]['mean_ci95_ms'][0] for v,a in zip(means,arms)];hi=[m[a]['mean_ci95_ms'][1]-v for v,a in zip(means,arms)]
        ax.barh(y,means,xerr=[lo,hi],color=[GREEN if a.startswith('C') else '#74A9CF' for a in arms],height=.6,error_kw={'elinewidth':.8,'capsize':2})
        ax.set(yticks=y,yticklabels=[LABEL[a] for a in arms],xlabel='Mean latency per question (ms)');ax.invert_yaxis();decorate(ax,'x');ax.set_title(title,loc='left')
    limit=100*np.ceil(max(m['mean_latency_ms'] for s in summary.values() for m in s['metrics'].values())*1.1/100)
    axes[0].set(xlim=(0,limit),xticks=np.linspace(0,limit,5))
    fig.tight_layout(w_pad=1.2);save(fig,'Figure_7_Repeated_End_to_End_Latency')

def factorial(studies,summary):
    cells=['prior_full','prior_pruned','new_full','new_pruned'];labels=['Prior / full','Prior / pruned','New / full','New / pruned']
    fig,axes=plt.subplots(1,2,figsize=(6.5,3.1))
    ax=axes[0]
    for i,(arm,color,marker) in enumerate([('full',BLUE,'o'),('div80',ORANGE,'s')]):
        ax.plot(range(4),[studies['factorial_'+c]['metrics'][arm]['accuracy_pct'] for c in cells],marker=marker,color=color,lw=1,label='Full vision' if arm=='full' else 'DivPrune-80')
        initial=studies['factorial_initial_checkpoint']['metrics'][arm]['accuracy_pct'];ax.axhline(initial,color=color,ls=':',lw=.8)
    ax.set(xticks=range(4),xticklabels=labels,ylabel='Exact match (%)');ax.tick_params(axis='x',rotation=25);ax.legend(frameon=False,fontsize=7);panel(ax,'a','Controlled adaptation');decorate(ax)
    ax=axes[1];names=['data_effect_average_over_training_input','pruned_training_effect_average_over_data','data_by_pruned_training_interaction']
    for offset,(arm,color) in enumerate([('full',BLUE),('div80',ORANGE)]):
        for j,name in enumerate(names):
            e=next(x for x in summary['effects'] if x['inference_arm']==arm and x['contrast']==name)
            p=e['delta_pp'];lo,hi=e['ci95_pp'];ax.errorbar(p,j+(.1 if offset else -.1),xerr=[[max(0,p-lo)],[max(0,hi-p)]],fmt='o',color=color,capsize=2,ms=3)
    ax.set(yticks=range(3),yticklabels=['New data','Pruned training','Interaction'],xlabel='Conditional accuracy effect (pp)');ax.axvline(0,color=GRAY,ls='--',lw=.8);ax.invert_yaxis();panel(ax,'b','Factor contrasts');decorate(ax,'x')
    fig.tight_layout(w_pad=1.3);save(fig,'Figure_8_Adaptation_Factor_Controls')

def all_token_distributions(study):
    arms=list(study['metrics']);m=study['metrics'];reason_order=['response_saturation','max_budget','fixed_budget','diagnostic_expansion','no_pruning']
    short={'response_saturation':'Criterion','max_budget':'Ceiling','fixed_budget':'Fixed','diagnostic_expansion':'Diagnostic','no_pruning':'Full'}
    colors=[BLUE,ORANGE,GRAY,GREEN,'#CC79A7']
    for page,start in enumerate(range(0,len(arms),3),1):
        subset=arms[start:start+3];fig,axes=plt.subplots(len(subset),3,figsize=(6.5,2.3*len(subset)),squeeze=False)
        for i,a in enumerate(subset):
            metric=m[a];hist={int(k):v for k,v in metric['token_histogram'].items()};x=sorted(hist)
            ax=axes[i,0];ax.bar(x,[hist[k] for k in x],width=4 if len(x)>1 else 6,color=BLUE)
            if max(x)-min(x)<12:ax.set_xlim(min(x)-12,max(x)+12)
            ax.set(title=LABEL[a],xlabel='Retained tokens',ylabel='Questions');decorate(ax)
            ax=axes[i,1];q=metric['token_quantiles'];p=[q[f'p{k}'] for k in [0,5,25,50,75,95,100]]
            ax.plot([p[0],p[-1]],[0,0],color=GRAY,lw=1);ax.plot([p[2],p[4]],[0,0],color=BLUE,lw=5);ax.plot(p[3],0,'|',color='black',ms=13);ax.scatter([p[1],p[5]],[0,0],s=14,color=ORANGE,zorder=3)
            ax.set(yticks=[],xlabel='Retained tokens',title='Quantiles');ax.set_ylim(-1,1)
            ax.text(.5,.13,f'P5 / P50 / P95\n{p[1]} / {p[3]} / {p[5]}',ha='center',transform=ax.transAxes,fontsize=8)
            ax=axes[i,2];left=0
            for reason,color in zip(reason_order,colors):
                count=metric['stopping_reasons'].get(reason,0);pct=count/metric['n']*100
                if pct:
                    ax.barh(0,pct,left=left,color=color,height=.45,label=f'{short[reason]} ({pct:.1f}%)');left+=pct
            ax.set(xlim=(0,100),ylim=(-.6,.6),yticks=[],xticks=[0,50,100],xlabel='Questions (%)',title='Stopping reason')
            ax.legend(loc='upper center',bbox_to_anchor=(.5,1),frameon=False,fontsize=7,ncol=1)
        fig.tight_layout(h_pad=2,w_pad=1);save(fig,f'Figure_S{page}_Complete_Token_Distributions')

def stopping_trajectories():
    rows=[json.loads(s) for s in (OUT/'scienceqa2017_complete_ablations.jsonl').read_text(encoding='utf8').splitlines()]
    chosen=[]
    for count in [65,89,137,144]:
        candidates=[r for r in rows if r['results']['C']['retained_tokens']==count]
        if count==144:candidates=[r for r in candidates if r['results']['C']['stopping_reason']=='max_budget']
        chosen.append(candidates[0])
    fig,axes=plt.subplots(3,1,figsize=(6.5,5.6),sharex=True)
    colors=[BLUE,ORANGE,GREEN,'#CC79A7']
    for row,color in zip(chosen,colors):
        c=row['results']['C'];trace=c['trace'];x=[t['retained_tokens'] for t in trace]
        label=f'Question {row["doc_id"]}: {c["retained_tokens"]} tokens'
        axes[0].plot(x,[t['sufficiency'] for t in trace],'-o',ms=3,lw=1,color=color,label=label)
        axes[1].plot(x[1:],[t['response_change'] for t in trace[1:]],'-o',ms=3,lw=1,color=color)
        axes[2].plot(x,[t['stable_steps'] for t in trace],'-o',ms=3,lw=1,color=color)
    for ax in axes:decorate(ax)
    axes[0].axhline(.82,color=GRAY,ls='--',lw=.9);axes[0].set_ylabel('Feature agreement');axes[0].legend(frameon=False,ncol=2,fontsize=8,loc='best')
    axes[1].axhline(.002,color=GRAY,ls='--',lw=.9);axes[1].set_ylabel('Response change')
    axes[2].axhline(2,color=GRAY,ls='--',lw=.9);axes[2].set(ylabel='Stability counter',xlabel='Retained visual tokens',xticks=[41,53,65,77,89,101,113,125,137,144])
    for i,title in enumerate(['Current agreement and threshold','Consecutive feature-response changes','Stable-change counter and patience']):panel(axes[i],chr(97+i),title)
    fig.tight_layout();save(fig,'Figure_S9_Stopping_Trajectories')
    (FIG/'Figure_S9_Case_Selection.json').write_text(json.dumps(dict(rule='First question at each final-count stratum 65,89,137,144; the 144-token case uses a ceiling stop; correctness was not used.',doc_ids=[r['doc_id'] for r in chosen]),indent=2),encoding='utf8')

def main():
    assert load('analysis_status.json')['complete']
    studies=load('all_studies.json');primary=load('primary_contrasts.json')
    method();budget(studies['scienceqa2017_complete_ablations']);ablations(studies['scienceqa2017_complete_ablations']);proxy()
    sensitivity(studies['scienceqa_validation_sensitivity']);efficacy(studies,primary);timing(load('timing_summary.json'))
    factorial(studies,load('factorial_summary.json'));all_token_distributions(studies['scienceqa2017_complete_ablations']);stopping_trajectories()
    manifest=[dict(stem=p.stem,formats=['pdf','svg','png'],language='English',raster_dpi=600) for p in sorted(FIG.glob('*.pdf'))]
    (FIG/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('Created',len(manifest),'publication figures')

if __name__=='__main__':main()
