#!/usr/bin/env python3
"""Read five REAL CSVs. New, local output only. No ML imports/training/network."""
import argparse,csv,hashlib,hmac,json,math,os,re,secrets,sys
from collections import Counter,defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote
from design_specs import CORE,EXTENDED,PROVENANCE,INTERACTION_FIELDS,COMPONENTS,SPECS,ASSIST
ROOT=Path(__file__).resolve().parents[1]; BASE=Path(__file__).resolve().parent
INPUTS=[('activity','data/daotao_ai/Activity Log at 134621 6112026.csv','utf-8-sig'),('grades','data/daotao_ai/Visual Grades Report at 134113 6112026.csv','utf-8-sig'),('skill_builder','data/assistment_2009/skill_builder_data_corrected_collapsed.csv','cp1252'),('non_skill_builder','data/assistment_2009/non_skill_builder_data_new.csv','utf-8-sig'),('full','data/assistment_2009/full_dataset.csv','utf-8-sig')]
NA={'','nan','na','null','none'}
NUM=re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')
PAYLOAD=re.compile(r'Gửi đáp án cho một câu hỏi\.\s*Id của câu hỏi là:\s*(input_[0-9a-f]{32}_\d+_\d+)=(choice_\d+)\s*')
ACTIONS={'Đăng ký khóa học.':'enrollment','Hủy đăng ký khóa học.':'unenrollment','Tạo báo cáo điểm của học viên.':'grade_report_created'}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rows(p,enc='utf-8-sig'):
 with p.open(encoding=enc,newline='') as f:
  r=csv.DictReader(f,strict=True)
  if not r.fieldnames or len(r.fieldnames)!=len(set(r.fieldnames)):raise ValueError('Missing/duplicate CSV headers')
  for i,row in enumerate(r,1):
   if None in row or any(v is None for v in row.values()):raise ValueError(f'CSV width invalid at {p.name} record {i}')
   yield i,row

def numeric(x):
 x=(x or '').strip()
 if not NUM.fullmatch(x):return None
 v=float(x)
 return v if math.isfinite(v) else None

def score(x):
 x=x.strip()
 if x.casefold()=='chưa làm':return 'not_done',None
 if x.casefold() in NA:return 'missing',None
 n=numeric(x)
 if n is None or n<0:return 'invalid',None
 return 'numeric',n

def csvout(p,fields,data):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='raise');w.writeheader();w.writerows(data)

def jsonout(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def inspect_source(key,rel,enc):
 """Exact aggregate profiles; never return identifying raw samples/minima."""
 cols=None; prof={}; users=set(); orders=set(); previous={}; anomalies=Counter(); eligibility=Counter(); validusers=Counter(); all_labels=Counter(); count=0; small=[]
 for n,r in rows(ROOT/rel,enc):
  count=n
  if cols is None:
   cols=list(r);prof={c:dict(missing=0,not_done=0,numeric=0,negative=0,zero=0,trim=0,multiline=0,invalid_numeric=0,min=None,max=None,distinct=set()) for c in cols}
  if key in ('activity','grades'):small.append((n,r))
  for c,raw in r.items():
   v=raw.strip();p=prof[c];p['trim']+=v!=raw;p['multiline']+='\n' in raw or '\r' in raw
   if v.casefold() in NA:p['missing']+=1;continue
   if v.casefold()=='chưa làm':p['not_done']+=1;continue
   p['distinct'].add(v);val=numeric(v)
   if val is not None:
    p['numeric']+=1;p['negative']+=val<0;p['zero']+=val==0
    if not (c.lower().endswith('id') or c in ('','ID','Tên đăng nhập')):
     p['min']=val if p['min'] is None else min(p['min'],val);p['max']=val if p['max'] is None else max(p['max'],val)
  if key in ('activity','grades'):continue
  u,o,q,c=(r[k].strip() for k in ('user_id','order_id','problem_id','correct'));users.add(u);all_labels[c]+=1
  if o in orders:anomalies['duplicate_order_id']+=1
  orders.add(o)
  if u in previous and int(o)<previous[u]:anomalies['raw_order_decreases_within_user']+=1
  previous[u]=int(o)
  sk=r['list_skill_ids' if key=='full' else 'skill_id'].strip()
  checks=[all(v.isdigit() for v in (u,o,q)),c in ('0','1'),bool(re.fullmatch(r'\d+',sk)),r['original'].strip()=='1']
  reasons=['invalid_keys','nonbinary_correct','missing_or_multiskill','not_original']
  fail=next((reason for reason,ok in zip(reasons,checks) if not ok),None)
  eligibility[fail or 'arithmetic_eligible']+=1
  if fail is None:validusers[u]+=1
  if c=='1' and r['attempt_count'].strip()!='1':anomalies['correct1_attempt_count_not1']+=1
 results=[]
 for c,p in prof.items():
  num=p['numeric'];observed=count-p['missing']-p['not_done']
  dtype='identifier/string' if c.lower().endswith('id') or c in ('','ID','Tên đăng nhập') else 'number' if num==observed and observed else 'string_or_state'
  results.append(dict(dataset=key,column=c,rows=count,inferred_type=dtype,nonmissing_count=observed,empty_na_count=p['missing'],not_done_count=p['not_done'],missing_rate=(p['missing']+p['not_done'])/count,numeric_count=num,negative_count=p['negative'],zero_count=p['zero'],distinct_nonmissing=len(p['distinct']),whitespace_changed=p['trim'],multiline_count=p['multiline'],numeric_min=p['min'],numeric_max=p['max']))
 summary=dict(rows=count,columns=cols,encoding=enc,learners=len(users) if users else None,anomalies=dict(anomalies),correct_distribution=dict(all_labels),filters=dict(eligibility),arithmetic_eligible_learners=len(validusers),arithmetic_next_step_targets=sum(max(0,n-1) for n in validusers.values()),approved_kt_events=eligibility['arithmetic_eligible'] if key in ('skill_builder','non_skill_builder') else 0,full_training_gate='CLOSED: skill semantics unverified and overlap' if key=='full' else '')
 return results,summary,small,orders


def design_tables(profiles,summaries):
 select=[]
 for ds in ('activity','grades'):
  for c in summaries[ds]['columns']:
   action='TRANSFORM';target='';role='';note=''
   if c in ('Email','Tên đầy đủ','Địa chỉ IP'):action,target,role,note='DROP','none','Không AI','PII không xuất vào dataset'
   elif c=='ID':action,target,role,note='UNVERIFIED','none','Chỉ có thể dùng crosswalk khi nguồn xác nhận','ID grades không có counterpart Activity; không export raw ID'
   elif c=='Tên đăng nhập':target,role,note='learner_id','BKT/DKT grouping; LR group split','Trim exact string + keyed HMAC; không export username'
   elif c=='Thời gian':target,role,note='timestamp','Sort observed sequence','ISO local naive; timezone unknown; invalid/ties được báo riêng'
   elif c=='Hành động':target,role,note='event_type,input_id,selected_answer','Filter/extract; không label','Regex toàn payload; raw text không export; input≠question≠skill'
   elif c=='Trang tương tác':target,role,note='course_id','Scope/truy vết','Chỉ trích course path hợp lệ; bỏ URL/HTML; không suy assignment'
   elif c=='Trạng thái':action,target,role,note='KEEP','enrollment_status','Learner snapshot metadata; không predictor tại thời điểm quá khứ','Giữ giá trị nguồn; snapshot time chưa biết'
   elif c in COMPONENTS:target,role,note='component_label,score,grade_status','Snapshot long; không interaction label','Giữ 82×34 ô kể cả not_done/missing; 0 vẫn numeric; max từng component chưa có'
   elif c=='Điểm tổng':target,role,note='aggregate_score,aggregate_grade_status','Learner snapshot; không predictor target','Numeric hoặc not_done/missing/invalid riêng; không join submission'
   elif c=='Điểm tối đa':action,target,role,note='KEEP','aggregate_max_score','Max tổng snapshot; không max component','42 chỉ ở mức tổng, không propagate'
   elif c=='Điểm quy đổi':target,role,note='reported_percent; aggregate_normalized_score','Đối chiếu tổng/max; không label','Reported percent chỉ quality check; recompute ratio tổng/max, không correct'
   else:raise AssertionError('Unhandled raw daotao column '+c)
   select.append(dict(record_kind='ORIGINAL',dataset=ds,field=c,decision=action,target_field=target,reason=note,model_or_preprocessing_role=role))
 for c in ['internal_event_id','interaction_order','event_type','input_id','selected_answer','observed_prior_input_submissions','normalized_score','prior_skill_attempts','prior_skill_accuracy','prior_accuracy']:
  select.append(dict(record_kind='DERIVED',dataset='target',field=c,decision='DERIVE',target_field=c,reason=SPECS[c][6],model_or_preprocessing_role=SPECS[c][7]))
 for c in ['question_id','attempt_id','skill_id','correct','assignment_id','attempt_count','response_time_ms','hint_count','hint_total','answer_type','score','max_score','content_version','graded_at','grade_version','grading_status']:
  select.append(dict(record_kind='NEW',dataset='target',field=c,decision='ADD',target_field=c,reason=SPECS[c][4]+'; giữ null hiện tại',model_or_preprocessing_role=SPECS[c][7]))
 csvout(BASE/'DAOTAO_FIELD_SELECTION.csv',list(select[0]),select)
 comp=[]
 for p in profiles:
  if p['dataset'] in ('activity','grades'):continue
  c=p['column'];cat,meaning,equiv,target,models,caution=ASSIST[c]
  comp.append(dict(dataset=p['dataset'],original_field=c,category=cat,meaning=meaning,daotao_equivalent=equiv,target_field=target,lr_bkt_dkt_role=models,caution=caution,rows=p['rows'],missing_count=p['empty_na_count']+p['not_done_count'],missing_rate=p['missing_rate'],negative_count=p['negative_count'],numeric_min=p['numeric_min'],numeric_max=p['numeric_max']))
 csvout(BASE/'ASSISTMENTS_FIELD_COMPARISON.csv',list(comp[0]),comp)
 spec=[]
 for k in INTERACTION_FIELDS:
  dtype,unit,nullable,req,origin,avail,rule,role=SPECS[k]
  spec.append(dict(field=k,level='core' if k in CORE else 'extended' if k in EXTENDED else 'provenance_extension',dtype=dtype,unit=unit,nullable=int(nullable),requirement=req,daotao_origin=origin,available_at=avail,transformation=rule,role=role))
 csvout(BASE/'TARGET_DATASET_SCHEMA.csv',list(spec[0]),spec)
 new=[]
 for c in ['correct','skill_id','question_id','attempt_id','content_version','graded_at','grade_version','grading_status','assignment_id','attempt_count','response_time_ms','hint_count','hint_total','answer_type','score','max_score']:
  required=c in ('correct','skill_id','question_id','attempt_id','content_version','graded_at','grade_version','grading_status')
  who='Giảng viên/chuyên môn duyệt mapping' if c=='skill_id' else 'Chủ nội dung/course staff; quản trị nếu cần nguồn log/grader'
  new.append(dict(field=c,priority='P0' if required else 'P1_optional',requirement=SPECS[c][3],reason=SPECS[c][7],potential_source=SPECS[c][4],support_needed=who,verification='Semantics nguồn + khóa đúng cấp + mẫu thật; nguồn daotao chưa verified',current_value='null'))
 new.extend([dict(field='timezone_and_server_sequence',priority='P0',requirement='ordering',reason='Xác minh ties/đồng hồ, không đoán UTC',potential_source='Export metadata/server documentation',support_needed='Người xuất/quản trị',verification='Timezone và source ordering được xác nhận',current_value='unknown'),dict(field='more_independent_learners_and_export_scope',priority='P0_evaluation',requirement='cohort',reason='2 learner submission không đủ ba split user-disjoint',potential_source='Hoạt động học thật được cấp phép',support_needed='Giảng viên/người quản lý dữ liệu',verification='Consent/scope; đủ classes và histories từng split; không synthetic',current_value='unverified scope')])
 csvout(BASE/'REQUIRED_NEW_FIELDS.csv',list(new[0]),new)


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=BASE/'outputs');ap.add_argument('--key-file',type=Path,default=ROOT/'.local_data_integration/pseudonym.key');a=ap.parse_args();out=a.output.resolve();kf=a.key_file.resolve()
 if out.exists():raise FileExistsError('Refuse overwrite: choose a NEW output folder under dataset_design/')
 if BASE not in out.parents or out==BASE:raise ValueError('Output must be a child directory of dataset_design (local-only)')
 if out==kf or out in kf.parents:raise ValueError('Key must stay outside exports')
 for name in ('DAOTAO_FIELD_SELECTION.csv','ASSISTMENTS_FIELD_COMPARISON.csv','TARGET_DATASET_SCHEMA.csv','REQUIRED_NEW_FIELDS.csv'):
  if (BASE/name).exists():raise FileExistsError('Design tables already exist; use --run-copy as described in README (no overwrite)')
 before={rel:sha(ROOT/rel) for _,rel,_ in INPUTS}
 if not kf.exists():
  if a.key_file!=ROOT/'.local_data_integration/pseudonym.key':raise FileNotFoundError('Requested private key does not exist')
  kf=BASE/'.private/learner_hmac.key';kf.parent.mkdir(exist_ok=True)
  if not kf.exists():
   fd=os.open(kf,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
   with os.fdopen(fd,'wb') as f:f.write(secrets.token_bytes(32))
 key=kf.read_bytes()
 if len(key)<32:raise ValueError('Key requires >=32 bytes')
 @lru_cache(maxsize=10000)
 def alias(v):
  if v.strip().casefold() in NA:return None
  return 'daotao_ai:learner:'+hmac.new(key,('daotao_ai\0'+v.strip()).encode(),hashlib.sha256).hexdigest()[:24]
 out.mkdir(parents=True);profiles=[];summaries={};data={};orders={}
 for ds,rel,enc in INPUTS:
  pr,summary,small,ids=inspect_source(ds,rel,enc);profiles+=pr;summaries[ds]=summary;data[ds]=small
  if ids:orders[ds]=ids
  print(f'Read {ds}: {summary["rows"]} records, {len(summary["columns"])} columns',flush=True)
 design_tables(profiles,summaries)
 csvout(out/'SOURCE_COLUMN_PROFILE.csv',list(profiles[0]),profiles)
 overlap=[dict(source_a=x,source_b=y,shared_order_ids=len(orders[x]&orders[y]),policy='SEPARATE; no merge') for x,y in [('skill_builder','non_skill_builder'),('skill_builder','full'),('non_skill_builder','full')]]
 csvout(out/'ASSISTMENTS_OVERLAP.csv',list(overlap[0]),overlap);del orders
 events=[];learners={};sourcehash=before[INPUTS[0][1]][:16]
 def learner_row(uid):return dict(source='daotao_ai',learner_id=uid,in_activity=0,in_grades=0,enrollment_status=None,aggregate_score=None,aggregate_max_score=None,aggregate_normalized_score=None,aggregate_grade_status=None,snapshot_at=None)
 for n,r in data['activity']:
  uid=alias(r['Tên đăng nhập']);action=r['Hành động'].strip();is_submit=action.startswith('Gửi đáp án cho một câu hỏi.');m=PAYLOAD.fullmatch(action)
  try:ts=datetime.strptime(r['Thời gian'].strip(),'%d/%m/%Y %H:%M:%S').isoformat()
  except ValueError:ts=None
  course=re.search(r'/courses/(course-v1:[^/\s<>]+)/',r['Trang tương tác'])
  e=dict(source='daotao_ai',internal_event_id=f'daotao_ai:activity:{sourcehash}:record:{n}',source_record=n,learner_id=uid,timestamp=ts,timestamp_valid=int(ts is not None),timestamp_timezone_status='unknown_export_timezone',interaction_order=None,event_type='answer_submission' if is_submit else ACTIONS.get(action,'unknown'),input_id='daotao_ai:input:'+m.group(1) if m else None,selected_answer=m.group(2) if m else None,input_parse_status='parsed' if m else 'unparsed_submission' if is_submit else 'not_submission',course_id='daotao_ai:'+unquote(course.group(1)) if course else None)
  events.append(e)
  if uid:learners.setdefault(uid,learner_row(uid))['in_activity']=1
 events.sort(key=lambda e:(e['learner_id'] or '',e['timestamp'] or '',e['source_record']))
 grouped=defaultdict(list)
 for e in events:grouped[e['learner_id']].append(e)
 prior=Counter();submissions=[]
 for uid,ev in grouped.items():
  valid=bool(uid) and all(e['timestamp_valid'] for e in ev) and len({e['timestamp'] for e in ev})==len(ev)
  for rank,e in enumerate(ev,1):
   e['interaction_order']=rank if valid else None
   if e['event_type']=='answer_submission':
    pair=uid,e['input_id'];sub=dict(e);sub['observed_prior_input_submissions']=prior[pair] if valid and e['input_id'] else None
    if e['input_id']:prior[pair]+=1
    submissions.append(sub)
 csvout(out/'daotao_events_clean.csv',list(events[0]),events)
 csvout(out/'daotao_submissions_clean.csv',list(submissions[0]),submissions)
 gradeslong=[];gradetotals={};gradehash=before[INPUTS[1][1]][:16]
 for n,r in data['grades']:
  uid=alias(r['Tên đăng nhập'])
  if uid in gradetotals:raise ValueError('Duplicate grades learner; cannot reconcile snapshots')
  st,total=score(r['Điểm tổng']);ms,mx=score(r['Điểm tối đa']);ps,pct=score(r['Điểm quy đổi']);gradetotals[uid]=(st,total,mx,pct)
  lr=learners.setdefault(uid,learner_row(uid));lr.update(in_grades=1,enrollment_status=r['Trạng thái'].strip() or None,aggregate_score=total,aggregate_max_score=mx,aggregate_normalized_score=total/mx if total is not None and mx and 0<=total<=mx else None,aggregate_grade_status=st)
  for col in COMPONENTS:
   state,value=score(r[col])
   gradeslong.append(dict(source='daotao_ai',learner_id=uid,grade_snapshot_id=f'daotao_ai:grades:{gradehash}:record:{n}',source_record=n,component_label=col,grade_status=state,score=value,max_score=None,normalized_score=None,question_id=None,input_id=None,attempt_id=None,skill_id=None,correct=None,snapshot_at=None))
 csvout(out/'daotao_grades_long.csv',list(gradeslong[0]),gradeslong)
 lrrows=sorted(learners.values(),key=lambda r:r['learner_id'] or '')
 csvout(out/'daotao_learners_clean.csv',list(lrrows[0]),lrrows)
 interactions=[]
 for s in submissions:
  v={k:None for k in INTERACTION_FIELDS}
  for k in INTERACTION_FIELDS:
   if k in s:v[k]=s[k]
  interactions.append(v)
 csvout(out/'daotao_interactions_partial.csv',INTERACTION_FIELDS,interactions)
 # Table quality denominator is always the table's own row count; 0 is never null.
 quality=[]
 for file,rs in [('daotao_events_clean.csv',events),('daotao_submissions_clean.csv',submissions),('daotao_grades_long.csv',gradeslong),('daotao_learners_clean.csv',lrrows),('daotao_interactions_partial.csv',interactions)]:
  for f in rs[0]:
   missing=sum(r[f] is None or r[f]=='' for r in rs);present=len(rs)-missing;invalid=0
   for r in rs:
    val=r[f]
    if val is None or val=='':continue
    if f in ('learner_id',) and not re.fullmatch(r'daotao_ai:learner:[0-9a-f]{24}',val):invalid+=1
    if f=='input_id' and not re.fullmatch(r'daotao_ai:input:input_[0-9a-f]{32}_\d+_\d+',val):invalid+=1
    if f=='correct' and val not in (0,1):invalid+=1
    if f=='score' and (not math.isfinite(val) or val<0):invalid+=1
   quality.append(dict(table=file,field=f,rows=len(rs),nonmissing_count=present,valid_count=present-invalid,invalid_count=invalid,missing_count=missing,missing_rate=missing/len(rs),valid_rate=(present-invalid)/len(rs),validity_scope='format/range only; not verified question/skill/attempt semantics'))
 csvout(out/'FIELD_VALIDITY.csv',list(quality[0]),quality)
 numeric_grade=[g for g in gradeslong if g['grade_status']=='numeric'];gstates=Counter(g['grade_status'] for g in gradeslong)
 actions=Counter(e['event_type'] for e in events);submission_users={s['learner_id'] for s in submissions if s['learner_id']}
 checks=[]
 for uid,(state,total,mx,pct) in gradetotals.items():
  if total is not None:
   vals=[g['score'] for g in gradeslong if g['learner_id']==uid and g['score'] is not None]
   checks.append(abs(sum(vals)-total)<1e-8 and mx is not None and mx>0 and pct is not None and abs(total/mx*100-pct)<=.0051)
 old=json.loads((ROOT/'data_integration/supervisor_gap_report/AUDIT_RESULTS.json').read_text(encoding='utf-8-sig'))
 reconciled=(len(events)==old['activity']['rows'] and len(submissions)==old['activity']['submissions'] and len(numeric_grade)==old['grades']['component_numeric_cells'] and len(gradeslong)==old['grades']['component_cells'])
 if not reconciled:raise AssertionError('Changed snapshot counts; review report assumptions before publishing')
 if not all(checks):raise AssertionError('Aggregate grade reconciliation failure')
 stages=[('activity_raw',len(events)),('activity_valid_learner',sum(bool(e['learner_id']) for e in events)),('activity_valid_timestamp',sum(e['timestamp_valid'] for e in events)),('activity_order_resolved',sum(e['interaction_order'] is not None for e in events)),('submission_events',len(submissions)),('submission_payload_parsed',sum(s['input_parse_status']=='parsed' for s in submissions)),('interactions_partial',len(interactions)),('grade_rows_raw',len(data['grades'])),('grade_cells_long',len(gradeslong)),('grade_cells_numeric',len(numeric_grade)),('grade_cells_not_done',gstates['not_done']),('learners_union',len(learners)),('verified_attempt_grade_links',0),('verified_question_skill_links',0),('supervised_lr_eligible',0),('bkt_eligible',0),('dkt_eligible',0),('learners_with_valid_kt_history_2plus',0)]
 csvout(out/'PROCESSING_COUNTS.csv',['stage','records'],[dict(stage=s,records=n) for s,n in stages])
 summary=dict(sources=summaries,counts=dict(stages),event_types=dict(actions),grade_states=dict(gstates),zero_grade_cells=sum(g['score']==0 for g in numeric_grade),submission_learners=len(submission_users),distinct_inputs=len({s['input_id'] for s in submissions if s['input_id']}),shared_learners=sum(r['in_activity'] and r['in_grades'] for r in lrrows),observed_repeat_submissions=sum(s['observed_prior_input_submissions'] is not None and s['observed_prior_input_submissions']>0 for s in submissions),numeric_total_rows_checked=len(checks),numeric_totals_reconciled=all(checks),previous_audit_counts_match=reconciled,overlap=overlap,model_training_run=False)
 jsonout(out/'SUMMARY.json',summary)
 after={rel:sha(ROOT/rel) for _,rel,_ in INPUTS}
 if before!=after:raise AssertionError('A source CSV changed')
 csvout(out/'SOURCE_CHECKSUMS.csv',['path','before_sha256','after_sha256','unchanged'],[dict(path=p,before_sha256=h,after_sha256=after[p],unchanged=1) for p,h in before.items()])
 manifest=dict(python=sys.version,source_hashes=before,source_hashes_unchanged=True,training_run=False,learner_key_path=str(kf.relative_to(ROOT)) if kf.is_relative_to(ROOT) else str(kf),pseudonymization='HMAC-SHA256 96 bits; source domain; secret excluded; not anonymization',script_hashes={p.name:sha(p) for p in (Path(__file__),BASE/'design_specs.py')},design_hashes={p.name:sha(p) for p in BASE.glob('*.csv')},output_hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()})
 jsonout(out/'RUN_MANIFEST.json',manifest)
 print(json.dumps({k:summary[k] for k in ('counts','grade_states','submission_learners','distinct_inputs','shared_learners','observed_repeat_submissions','previous_audit_counts_match')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
