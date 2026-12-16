import json
from datetime import datetime,timezone
from collections import Counter
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from traceguard.config import *
from traceguard.data import utc, entities, record_text, file_hash
from traceguard.retrieval import Engine, METHODS
from traceguard.generation import generate,available_models
from traceguard.gate import question_gate
from traceguard.integrated import NoveltyIndex, retrieve, VAE_DIR, ANOMALY_WEIGHT

st.set_page_config(page_title='TraceGuard | Evidence Workbench',page_icon='🛡️',layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1400px} [data-testid="stMetric"]{border:1px solid #2a3e53;padding:14px;border-radius:10px} h1{letter-spacing:-1.5px}</style>''',unsafe_allow_html=True)
@st.cache_resource(show_spinner='Loading security evidence and search indexes...')
def load(corpus_hash,dense):return Engine(load_dense=dense)
@st.cache_resource(show_spinner='Loading trained record-pattern model...')
def load_novelty(corpus_hash,checkpoint_hash,manifest_hash,_records):return NoveltyIndex(_records)
manifest_path=PROCESSED/'manifest.json'
if not manifest_path.exists():
    st.title('TraceGuard');st.error('Real dataset is not prepared. Run setup.bat from the extracted folder.');st.stop()
m=json.loads(manifest_path.read_text(encoding='utf-8'))
with st.sidebar:
    st.title('TRACEGUARD');st.caption('LOCAL SOC WORKBENCH')
    mode=st.radio('Workspace',['Investigate','Evidence explorer','Evaluation','About'])
    dense=st.checkbox('Enable semantic retrieval',value=(PROCESSED/'embeddings.npy').exists(),help='Uses local BGE embeddings; BM25 works without this.')
    st.caption('No external inference APIs. Data stays on this machine during queries.')
try: engine=load(m['corpus_sha256'],dense)
except Exception as e:st.error(f'Could not load index: {e}');st.info('Run setup.bat again, or disable semantic retrieval in the sidebar.');st.stop()
novelty=None
try:
    if (VAE_DIR/'manifest.json').exists() and (VAE_DIR/'weights.npz').exists():
        novelty=load_novelty(m['corpus_sha256'],file_hash(VAE_DIR/'weights.npz'),file_hash(VAE_DIR/'manifest.json'),engine.records)
except Exception as exc:
    st.warning('VAE unavailable: '+str(exc))
st.title('TraceGuard | Incident investigation')
st.caption('Historical security evidence · case and time filters · reconstruction-based triage · local cited answers')
a,b,c,d=st.columns(4);a.metric('Indexed records',f'{len(engine.records):,}');b.metric('Selected cases',len(m['selected_cases']));c.metric('Organizations',len(engine.orgs));d.metric('Inference','Local')
if mode=='About':
    st.subheader('Dataset and methodology');st.write('Historical embedded incident leads only. The corpus is not continuous traffic, and labels or case associations do not establish confirmed attacks. Timestamp is the recorded lead-observation time, not necessarily device event time. Case memberships were assigned retrospectively; this is a historical replay, not proof that memberships were known at the cutoff.')
    st.link_button('Dataset card','https://huggingface.co/datasets/witfoo/precinct6-cybersecurity');st.json(m);st.stop()
if mode=='Evaluation':
    st.subheader('Evaluation')
    st.caption('Separate the original benchmark from the new held-out VAE and anomaly-aware retrieval comparison.')
    tabs=st.tabs(['Integrated evaluation','VAE training','Original RAG benchmark'])
    with tabs[0]:
        out=RESULTS/'integrated'; manifest=out/'manifest.json'
        if not manifest.exists():st.info('Run evaluate_integrated.bat to evaluate the VAE and its contribution to retrieval on held-out cases.')
        else:
            meta=json.loads(manifest.read_text(encoding='utf-8'))
            if novelty is None or meta['corpus_sha256']!=m['corpus_sha256'] or meta['vae_weights_sha256']!=novelty.meta['weights_sha256']:st.warning('Results do not match the current corpus or trained VAE. Rerun evaluation.')
            else:
                st.caption(f"{meta['cases']} held-out cases · {meta['queries']} paired queries · top {meta['k']} evidence records")
                for label,name in [('Held-out reconstruction comparison','reconstruction.csv'),('Synthetic feature profile comparison','generation_profiles.csv'),('Relevance, abstention and anomaly exposure','retrieval_summary.csv'),('Paired differences and 95% bootstrap intervals','paired_ci.csv')]:
                    p=out/name
                    if p.exists():
                        st.markdown('**'+label+'**');df=pd.read_csv(p);st.dataframe(df,hide_index=True,use_container_width=True)
                        st.download_button('Save '+name,p.read_bytes(),name,key='dl_'+name)
                        if name=='retrieval_summary.csv':
                            metric=st.selectbox('Compare metric',['recall','mrr','slot_accuracy','flag_fraction','temporal_violation','cross_case']);st.bar_chart(df.pivot(index='method',columns='condition',values=metric))
                if meta.get('llm_rows',0) and (out/'llm_summary.csv').exists():
                    st.markdown('**Local Qwen answer pilot**');st.dataframe(pd.read_csv(out/'llm_summary.csv'),hide_index=True,use_container_width=True)
                else:st.caption('Run evaluate_answers.bat for the optional paired local Qwen answer pilot.')
                st.caption('Flag fraction is exposure to VAE-defined unusual patterns, not attack-detection accuracy. Profile statistics are descriptive. Literal citations do not prove semantic correctness.')
    with tabs[1]:
        if novelty is None:st.info('Run train_vae.bat first.')
        else:
            st.dataframe(pd.DataFrame(novelty.meta['split_counts']).T,use_container_width=True)
            if (VAE_DIR/'training.csv').exists():
                history=pd.read_csv(VAE_DIR/'training.csv');st.line_chart(history.set_index('epoch')[['loss','reconstruction','kl']])
            st.caption(f"Calibration MSE threshold: {novelty.threshold:.6f} · {novelty.model.latent} latent dimensions")
    with tabs[2]:
        p=RESULTS/'summary.csv'
        if p.exists():
            runinfo=RESULTS/'evaluation_manifest.json'
            if runinfo.exists() and json.loads(runinfo.read_text())['corpus_sha256']!=m['corpus_sha256']:st.warning('Original benchmark belongs to a different corpus.')
            df=pd.read_csv(p);st.dataframe(df,hide_index=True,use_container_width=True)
            st.download_button('Download original metrics',p.read_bytes(),'summary.csv','text/csv')
        else:st.info('Run research.bat for the original retrieval benchmark.')
    st.stop()
org=st.selectbox('Organization',sorted(engine.orgs))
cases=[c for o,c in m['selected_cases'] if o==org and (o,c) in engine.cases]
if not cases:st.warning('No selected cases for organization.');st.stop()
case=st.selectbox('Incident',cases,format_func=lambda c:f'{c}  ·  {len(engine.cases[(org,c)])} records')
case_rows=sorted([engine.records[i] for i in engine.cases[(org,case)]],key=lambda r:r['timestamp'])
lo,hi=case_rows[0]['timestamp'],case_rows[-1]['timestamp']
cutoff_raw=st.text_input('Investigation cutoff (UTC ISO 8601)',utc(hi),key='cutoff_'+org+'_'+case)
try:
    dt=datetime.fromisoformat(cutoff_raw.replace('Z','+00:00'))
    if dt.tzinfo is None:raise ValueError('Timezone required')
    cutoff=dt.timestamp()
except ValueError:st.error('Enter an ISO UTC time with Z or an explicit offset.');st.stop()
visible=[r for r in case_rows if r['timestamp']<=cutoff]
st.caption(f'{len(visible)} of {len(case_rows)} indexed case records available at this cutoff. Range: {utc(lo)} – {utc(hi)}.')
if mode=='Investigate':
    st.subheader('1. Review unusual records')
    question_key='question_'+org+'_'+case
    if novelty is None:
        st.info('Train the VAE with train_vae.bat to enable reconstruction-based triage. Search and Qwen remain available.')
    elif visible:
        flagged=[r for r in visible if novelty.scores[r['id']]>novelty.threshold]
        c1,c2,c3=st.columns(3);c1.metric('Flagged at cutoff',len(flagged));c2.metric('Visible evidence',len(visible));c3.metric('Calibration threshold',f'{novelty.threshold:.6f}')
        st.caption('Historical retrospective scores. High reconstruction error means unusual relative to training, not confirmed malicious activity. Parameters may have been fitted later than the chosen cutoff.')
        ranked=novelty.top(visible,10)
        st.dataframe(pd.DataFrame([{'record_id':r['id'],'observed_utc':utc(r['timestamp']),'type':r['message_type'],'reconstruction_mse':novelty.scores[r['id']],'flagged':novelty.scores[r['id']]>novelty.threshold,'model_split':novelty.splits[r['id']]} for r in ranked]),hide_index=True,use_container_width=True)
        selected=st.selectbox('Record to investigate',ranked,format_func=lambda r:f"{utc(r['timestamp'])} · {r['message_type']} · {r['id'][:15]}")
        if st.button('Use selected record in question'):
            st.session_state[question_key]=f"What activity was recorded for the event observed at {utc(selected['timestamp'])} ({selected['message_type']}, stream {selected['stream_name']})? Describe the recorded fields and cite the evidence."
        with st.expander('How the trained VAE generates feature profiles'):
            st.caption('These continuous decoder values are synthetic numerical profiles, not real logs or evidence. They are never indexed or sent to Qwen.')
            count=st.slider('Profiles',3,15,5);seed=int(st.number_input('Random seed',min_value=0,max_value=4294967295,value=42,step=1))
            if st.button('Generate feature profiles'):
                synthetic=novelty.model.generate(count,seed)
                st.dataframe(pd.DataFrame(synthetic,columns=novelty.names),hide_index=True,use_container_width=True)
    elif not visible:st.info('No admissible evidence for this cutoff.')
    st.subheader('2. Search and generate a cited answer')
    left,right=st.columns([3,1]);q=left.text_area('Investigation question',key=question_key,placeholder='What activity was recorded, and which accounts or hosts were involved?',height=90)
    methods=['metadata']+(['metadata_vae'] if novelty else [])+(['traceguard']+(['traceguard_vae'] if novelty else []) if dense else [])
    labels={'metadata':'Case/time-filtered BM25','metadata_vae':'BM25 + VAE anomaly-aware ranking','traceguard':'TraceGuard hybrid','traceguard_vae':'TraceGuard hybrid + VAE'}
    method=right.selectbox('Evidence ranking',methods,index=0,format_func=lambda x:labels[x])
    k=right.slider('Evidence budget',3,12,8)
    if method.endswith('_vae'):st.caption(f'Ranking combines 85% relevance rank with {ANOMALY_WEIGHT:.0%} reconstruction-error rank after applying case and time filters. A flagged record is not automatically malicious.')
    models=available_models();model=st.selectbox('Local answer model',['Evidence only (no LLM)']+models,index=1 if models else 0)
    if not models:st.info('Ollama unavailable. Retrieval still works; start Ollama and pull qwen2.5:3b-instruct to generate answers.')
    if st.button('Investigate',type='primary',disabled=not q.strip()):
        with st.spinner('Retrieving evidence...'):
            result=retrieve(engine,q,org,case,cutoff,method,k,novelty=novelty);safe=[r for r in result['records'] if case in r['incidents'] and r['org_id']==org and r['timestamp']<=cutoff]
            ok,reason=question_gate(q,safe)
            answer=({'status':'insufficient','observations':[],'missing':reason,'invalid_citations':0} if not ok else generate(q,safe,model)) if model!='Evidence only (no LLM)' else {'status':'retrieval only','observations':[],'missing':'No generated assessment. Inspect retrieved evidence below.','invalid_citations':0}
            st.session_state['investigation']={'case':case,'org':org,'cutoff':cutoff,'question':q,'result':result,'answer':answer,'model':model,'corpus_sha256':m['corpus_sha256'],'novelty':{r['id']:novelty.describe(r['id']) for r in safe} if novelty else {},'vae_weights_sha256':novelty.meta['weights_sha256'] if novelty else None}
    inv=st.session_state.get('investigation')
    if inv and (inv['case'],inv['org'],inv['cutoff'],inv['corpus_sha256'],inv.get('vae_weights_sha256'))==(case,org,cutoff,m['corpus_sha256'],novelty.meta['weights_sha256'] if novelty else None):
        result=inv['result'];answer=inv['answer'];st.subheader('Investigation result');st.caption(inv['question']+' · '+result['method']);cols=st.columns(3);cols[0].metric('Candidates',result['pool']);cols[1].metric('Admissible case records',result['admissible']);cols[2].metric('Retrieval latency',f"{result['latency_ms']:.1f} ms")
        if answer['status']=='supported':st.success('Citation quotes verified. Statements are model interpretations, not independently verified entailment. Review sources.')
        else:st.warning(answer['missing'])
        for obs in answer['observations']:
            st.write(obs['statement']);st.code(obs['quote']);st.caption('Artifact: '+obs['record_id'])
        st.subheader('Ranked evidence');
        for r,score in zip(result['records'],result['scores']):
            admissible=case in r['incidents'] and r['timestamp']<=cutoff
            with st.expander(f"{'ADMISSIBLE' if admissible else 'EXCLUDED'} · {utc(r['timestamp'])} · {r.get('message_type','')} · {r['id'][:12]} · {score:.4f}"):
                st.code(record_text(r));
                if r['id'] in inv.get('novelty',{}):st.json(inv['novelty'][r['id']])
                st.json(r)
        st.download_button('Export investigation JSON',json.dumps(inv,indent=2,ensure_ascii=False),'investigation.json','application/json')
        report=['# TraceGuard investigation',f'Case: {case}',f'Organization: {org}',f'Cutoff: {utc(cutoff)}',f'Question: {inv["question"]}',f'Method: {result["method"]}',f'Status: {answer["status"]}',answer['missing'],'## Observations']
        for obs in answer['observations']:
            report.extend([obs['statement'],f'Artifact: {obs["record_id"]}',f'Quote: {obs["quote"]}'])
        report.extend(['## Retrieved artifact IDs',*[r['id'] for r in result['records']], '## VAE annotations (not evidence of attack)',*[f'{rid}: {info}' for rid,info in inv.get('novelty',{}).items()], 'Note: quoted evidence verified literally; conclusions require analyst review.'])
        st.download_button('Export readable report', '\n\n'.join(report), 'investigation.md','text/markdown')
    elif inv:st.info('Case, cutoff, corpus or VAE checkpoint changed. Run a new investigation.')
st.divider();st.subheader('3. Review original evidence and timeline')
if not visible:st.info('No evidence at selected cutoff.');st.stop()
frame=pd.DataFrame(visible);frame['observed_utc']=pd.to_datetime(frame['timestamp'],unit='s',utc=True);frame['display_type']=frame['message_type'].replace('', 'Unspecified')
fig=go.Figure();
for typ,g in frame.groupby('display_type'):
    fig.add_scatter(x=g['observed_utc'],y=[typ]*len(g),mode='markers',name=typ,text=g['id'],hovertemplate='%{x}<br>%{text}<extra></extra>')
fig.update_layout(height=330,showlegend=False,margin=dict(l=10,r=10,t=15,b=10),template='plotly_dark');st.plotly_chart(fig,use_container_width=True)
st.subheader('Observed entities');counts=Counter(e for r in visible for e in entities(r));
if counts:st.bar_chart(pd.DataFrame(counts.most_common(15),columns=['entity','records']).set_index('entity'))
# Bipartite record/entity graph with deterministic layout (first 20 records for display only).
import math
sample=visible[:20]; es=sorted({e for r in sample for e in entities(r)})[:40]
if es:
    positions={e:(1,i) for i,e in enumerate(es)};positions.update({r['id']:(0,i*(max(1,len(es)-1)/max(1,len(sample)-1))) for i,r in enumerate(sample)})
    xx=[];yy=[]
    for r in sample:
        for e in entities(r)&set(es):
            x,y=positions[r['id']];u,v=positions[e];xx.extend([x,u,None]);yy.extend([y,v,None])
    graph=go.Figure(go.Scatter(x=xx,y=yy,mode='lines',line=dict(width=1,color='#63758b'),hoverinfo='skip'))
    for ns,name,color in [([r['id'] for r in sample],'Artifacts','#4ac9b0'),(es,'Entities','#82aaff')]:
        graph.add_scatter(x=[positions[n][0] for n in ns],y=[positions[n][1] for n in ns],mode='markers+text',text=[n[:13] for n in ns],hovertext=ns,textposition='middle right',name=name,marker=dict(color=color,size=9))
    graph.update_layout(height=500,template='plotly_dark',xaxis=dict(visible=False,range=[-.15,1.65]),yaxis=dict(visible=False),margin=dict(l=0,r=0,t=10,b=0));st.plotly_chart(graph,use_container_width=True);st.caption('Graph derived from record/entity fields; display capped at 20 records and 40 entities.')
st.subheader('Evidence table');cols=['id','observed_utc','message_type','stream_name','action','username','src_host','dst_host']
if novelty is not None:
    frame['reconstruction_mse']=frame['id'].map(novelty.scores);frame['flagged']=frame['reconstruction_mse']>novelty.threshold;cols+=['reconstruction_mse','flagged']
st.dataframe(frame[cols],hide_index=True,use_container_width=True);st.download_button('Download admissible evidence CSV',frame.to_csv(index=False),'evidence.csv','text/csv')
