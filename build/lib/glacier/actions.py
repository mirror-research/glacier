# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Mirror. Original AndroidControl action schema credited to Google Research; see NOTICE.
"""Mirror research parser and scoring helpers (locally staged; provenance review in NOTICE)."""
import re, math

def legacy_parse(raw):
 match=re.search(r'actions\s*:\s*(.*)',raw,re.I|re.S)
 if not match:return {'valid':False,'op':'INVALID','action':'INVALID'}
 text=match.group(1).split('<|')[0].strip();op=text.split()[0]if text.split()else'INVALID';allowed={'CLICK','LONG_PRESS','TYPE','SCROLL','OPEN_APP','PRESS_BACK','PRESS_HOME','WAIT','COMPLETE'};r={'valid':op in allowed,'op':op,'action':text}
 if op in('CLICK','LONG_PRESS'):
  m=re.search(r'\[\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]\]',text);r['coordinate']=[int(x)for x in m.groups()]if m else None;r['valid']=r['valid']and bool(m)and all(0<=v<=1000 for v in r['coordinate'])
 if op in('TYPE','OPEN_APP','SCROLL'):
  m=re.search(r'\[(.*)\]',text,re.S);r['payload']=m.group(1)if m else None;r['valid']=r['valid']and m is not None
 return r

def f1(a,b):
 a=set(a.lower().split());b=set(b.lower().split());return 2*len(a&b)/(len(a)+len(b))if a or b else 0

def legacy_score(raw,row):
 p=legacy_parse(raw);gold=row['gold'];op=row['operation'];type_match=p['op']==op;point=None;payload=None;detail=False
 if op in('CLICK','LONG_PRESS'):
  point=bool(p.get('coordinate'))and math.dist(p['coordinate'],row['coordinate'])<=140;detail=bool(point)
 elif op in('TYPE','OPEN_APP'):
  payload=p.get('payload')==re.search(r'\[(.*)\]',gold,re.S).group(1);pred=p['action'].split();gt=gold.split();detail=p['action']==gold or(len(pred)>1 and len(gt)>1 and f1(pred[1],gt[1])>.5)
 else:detail=p['action']==gold
 return{'operation_correct':type_match,'joint_official_reference':bool(type_match and detail),'coordinate_correct':point,'payload_exact':payload,'invalid':not p['valid'],'predicted_operation':p['op'],'parsed':p}

def parse(raw):
 p=legacy_parse(raw);op=p['op'];text=p['action']
 if op in('COMPLETE','WAIT','PRESS_BACK','PRESS_HOME'):p['valid']=p['valid']and text==op
 elif op in('CLICK','LONG_PRESS'):
  p['valid']=bool(p['valid']and re.fullmatch(op+r'\s*(?:<point>\s*)?\[\[\s*\d+\s*,\s*\d+\s*\]\](?:\s*</point>)?',text))
 elif op in('TYPE','OPEN_APP','SCROLL'):
  p['valid']=bool(p['valid']and re.fullmatch(op+r'\s+\[.*\]',text,re.S))
  if op=='SCROLL':p['valid']=p['valid']and p['payload']in('UP','DOWN','LEFT','RIGHT')
  if op=='OPEN_APP':p['valid']=p['valid']and bool(p['payload'].strip())
 return p

def score(raw,row):
 m=legacy_score(raw,row);m['parsed']=parse(raw);m['invalid']=not m['parsed']['valid'];m['joint_official_reference']=bool(m['joint_official_reference']and not m['invalid']);return m

def native_score(raw,row):
 m=score(raw,row);p=m['parsed'];m['joint_official_reference']=bool(m['joint_official_reference']and p['valid'])
 if row['operation']in('TYPE','OPEN_APP'):detail=m['payload_exact']
 elif row['operation']in('CLICK','LONG_PRESS'):detail=m['coordinate_correct']
 else:detail=p['action']==row['gold']
 m['joint_strict']=bool(m['operation_correct']and detail and p['valid'])
 return m
