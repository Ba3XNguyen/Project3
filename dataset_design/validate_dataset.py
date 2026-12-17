#!/usr/bin/env python3
"""Independent assertions on real output/source lineage; no model imports."""
import argparse,csv,hashlib,hmac,json,re,math
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p,enc='utf-8-sig'):
 with p.open(encoding=enc,newline='') as f:return list(csv.DictReader(f,strict=True))
def write_json(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=BASE/'outputs');a=ap.parse_args();out=a.output.resolve();manifest=json.loads((out/'RUN_MANIFEST.json').read_text());passed=[]
 def check(ok,name):
  if not ok:raise AssertionError(name)
  passed.append(name)
 for rel,h in manifest['source_hashes'].items():check(sha(ROOT/rel)==h,'Source unchanged: '+rel)
 for file,h in manifest['output_hashes'].items():check(sha(out/file)==h,'Output checksum: '+file)
 design_dir=Path(manifest.get('design_dir',str(BASE)))
 for file,h in manifest['design_hashes'].items():check(sha(design_dir/file)==h,'Design checksum: '+file)
 for file,h in manifest['script_hashes'].items():check(sha(BASE/file)==h,'Script snapshot: '+file)
 activity=read(ROOT/'data/daotao_ai/Activity Log at 134621 6112026.csv');grades=read(ROOT/'data/daotao_ai/Visual Grades Report at 134113 6112026.csv')
 ev=read(out/'daotao_events_clean.csv');sub=read(out/'daotao_submissions_clean.csv');gl=read(out/'daotao_grades_long.csv');learn=read(out/'daotao_learners_clean.csv');inter=read(out/'daotao_interactions_partial.csv')
 keypath=Path(manifest['learner_key_path']);keypath=keypath if keypath.is_absolute() else ROOT/keypath;key=keypath.read_bytes()
 def anon(raw):return 'daotao_ai:learner:'+hmac.new(key,('daotao_ai\0'+raw.strip()).encode(),hashlib.sha256).hexdigest()[:24]
 eids={e['internal_event_id'] for e in ev};uids={e['learner_id'] for e in learn};emap={e['internal_event_id']:e for e in ev};smap={s['internal_event_id']:s for s in sub}
 check(len(ev)==len(activity) and len(eids)==len(ev),'Activity row conservation and unique technical lineage')
 check(len(uids)==len(learn)==len({anon(r['Tên đăng nhập']) for r in activity+grades}),'Learner union and pseudonym collision check')
 for e in ev:
  n=int(e['source_record']);r=activity[n-1]
  check(e['learner_id']==anon(r['Tên đăng nhập']),'Activity pseudonym record '+str(n))
  check(e['timestamp']==datetime.strptime(r['Thời gian'].strip(),'%d/%m/%Y %H:%M:%S').isoformat(),'Timestamp source conservation '+str(n))
  check(e['timestamp_timezone_status']=='unknown_export_timezone','No invented timezone '+str(n))
  m=re.fullmatch(r'Gửi đáp án cho một câu hỏi\.\s*Id của câu hỏi là:\s*(input_[0-9a-f]{32}_\d+_\d+)=(choice_\d+)\s*',r['Hành động'].strip())
  if m:
   check(e['input_id']=='daotao_ai:input:'+m.group(1) and e['selected_answer']==m.group(2),'Exact observed input and choice '+str(n))
  else:check(not e['input_id'] and not e['selected_answer'],'No invented submission fields '+str(n))
 check(set(smap)=={e['internal_event_id'] for e in ev if e['event_type']=='answer_submission'},'Submissions exact event subset')
 for s in sub:check(all(s[k]==emap[s['internal_event_id']][k] for k in emap[s['internal_event_id']]),'Submission projection '+s['source_record'])
 group=defaultdict(list)
 for e in ev:group[e['learner_id']].append(e)
 prefix=Counter()
 for uid,es in group.items():
  check([int(e['interaction_order']) for e in es]==list(range(1,len(es)+1)),'Learner order rank')
  check(all(x['timestamp']<y['timestamp'] for x,y in zip(es,es[1:])),'Strict observed temporal order')
  for e in es:
   if e['internal_event_id'] in smap:
    s=smap[e['internal_event_id']];pair=uid,s['input_id'];check(int(s['observed_prior_input_submissions'])==prefix[pair],'Strict prefix observed submissions '+s['source_record']);prefix[pair]+=1
 components=list(grades[0])[8:];check(len(components)==34,'34 source grade components')
 check(len(gl)==len(grades)*len(components),'Wide-to-long preserves ALL cells')
 seen=set();status=Counter();zero=0
 for g in gl:
  n=int(g['source_record']);r=grades[n-1];col=g['component_label'];identity=n,col;check(identity not in seen,'Unique grade source cell '+str(n)+' '+col);seen.add(identity)
  check(g['learner_id']==anon(r['Tên đăng nhập']),'Grade learner identity '+str(n)+' '+col)
  raw=r[col].strip();status[g['grade_status']]+=1
  if raw=='Chưa làm':check(g['grade_status']=='not_done' and g['score']=='','not_done distinct from zero')
  elif raw.casefold() in {'','na','nan','null','none'}:check(g['grade_status']=='missing' and not g['score'],'missing distinct from not_done')
  else:
   check(g['grade_status']=='numeric' and float(g['score'])==float(raw),'Exact component score preservation')
   zero+=float(g['score'])==0
  check(all(g[k]=='' for k in ['input_id','question_id','attempt_id','skill_id','correct','max_score','normalized_score','snapshot_at']),'No snapshot-to-attempt assumptions')
 check(seen=={(n,c) for n in range(1,len(grades)+1) for c in components},'Each raw grade cell appears exactly once')
 check(zero==2 and status['not_done']==2595 and status['numeric']==193,'Actual zero/not_done/numeric counts')
 lmap={l['learner_id']:l for l in learn}
 for n,r in enumerate(grades,1):
  l=lmap[anon(r['Tên đăng nhập'])];check(l['enrollment_status']==r['Trạng thái'].strip(),'Exact enrollment snapshot '+str(n))
  if r['Điểm tổng']=='Chưa làm':check(l['aggregate_score']=='' and l['aggregate_grade_status']=='not_done','Missing aggregate has separate status')
  else:
   check(float(l['aggregate_score'])==float(r['Điểm tổng']) and abs(float(l['aggregate_normalized_score'])-float(r['Điểm tổng'])/float(r['Điểm tối đa']))<1e-12,'Aggregate ratio only, not correctness')
 check({i['internal_event_id'] for i in inter}==set(smap) and len(inter)==len(sub),'Partial interactions exact submissions, no joined grade rows')
 unknown='question_id attempt_id skill_id correct assignment_id attempt_count response_time_ms hint_count hint_total answer_type score max_score normalized_score prior_skill_attempts prior_skill_accuracy prior_accuracy content_version grading_status graded_at grade_version'.split()
 for i in inter:
  check(all(i[k]=='' for k in unknown),'Unknown target fields stay null '+i['source_record'])
  s=smap[i['internal_event_id']];check(all(i[k]==s[k] for k in s),'Partial projection agrees with submissions '+i['source_record'])
 # Metadata/profile coverage includes every original ASSIST column (including the unnamed index).
 prof=read(out/'SOURCE_COLUMN_PROFILE.csv');comp=read(design_dir/'ASSISTMENTS_FIELD_COMPARISON.csv');selection=read(design_dir/'DAOTAO_FIELD_SELECTION.csv')
 for ds,rel,enc in [('skill_builder','skill_builder_data_corrected_collapsed.csv','cp1252'),('non_skill_builder','non_skill_builder_data_new.csv','utf-8-sig'),('full','full_dataset.csv','utf-8-sig')]:
  with (ROOT/'data/assistment_2009'/rel).open(encoding=enc,newline='') as f:columns=next(csv.reader(f))
  check(Counter(r['original_field'] for r in comp if r['dataset']==ds)==Counter(columns),'All original ASSIST fields compared: '+ds)
 for ds,rs in [('activity',activity),('grades',grades)]:check(Counter(r['field'] for r in selection if r['dataset']==ds and r['record_kind']=='ORIGINAL')==Counter(rs[0].keys()),'All daotao raw fields classified: '+ds)
 check(len(prof)==128 and len(comp)==81,'128 original column occurrences profiled; 81 ASSIST comparisons')
 for r in read(out/'FIELD_VALIDITY.csv'):
  allrows={'daotao_events_clean.csv':ev,'daotao_submissions_clean.csv':sub,'daotao_grades_long.csv':gl,'daotao_learners_clean.csv':learn,'daotao_interactions_partial.csv':inter}[r['table']];missing=sum(e[r['field']]=='' for e in allrows)
  check(int(r['missing_count'])==missing and int(r['rows'])==len(allrows) and abs(float(r['missing_rate'])-missing/len(allrows))<1e-12,'Missingness denominator '+r['table']+' '+r['field'])
 # Whitelist schemas exclude PII, raw action/URLs and learner business IDs.
 banned={'Email','Tên đầy đủ','Tên đăng nhập','Địa chỉ IP','ID','username','email','ip','full_name','raw_action','raw_url'}
 for rs in [ev,sub,gl,learn,inter]:check(not banned.intersection(rs[0]),'Output schema excludes direct PII/raw payload')
 secrets={r[k].strip() for r in grades for k in ['Email','Tên đầy đủ','Tên đăng nhập']}|{r[k].strip() for r in activity for k in ['Địa chỉ IP','Tên đăng nhập']}
 for path in out.glob('daotao*.csv'):
  text=path.read_text();check(not any(v and re.search(r'(?<!\w)'+re.escape(v)+r'(?!\w)',text) for v in secrets),'No original learner identities in '+path.name)
 # Numeric learner IDs in Grades are also absent as identity columns; source_record is lineage only.
 s=json.loads((out/'SUMMARY.json').read_text());check(s['counts']['supervised_lr_eligible']==s['counts']['bkt_eligible']==s['counts']['dkt_eligible']==0,'No fabricated supervised-ready data')
 check(s['previous_audit_counts_match'] and s['numeric_totals_reconciled'],'Audit reuse and snapshot arithmetic reconciliation')
 for rel,h in manifest['source_hashes'].items():check(sha(ROOT/rel)==h,'Source unchanged after validation: '+rel)
 write_json(out/'VALIDATION_REPORT.json',dict(status='PASS',assertions=len(passed),checks=passed,training_run=False,source_immutable=True,privacy_scope='PII values and schemas; pseudonymized output still PRIVATE',generated_by='validate_dataset.py real assertions'))
 print(json.dumps({'status':'PASS','assertions':len(passed),'tables':5,'training_run':False}))
if __name__=='__main__':main()
