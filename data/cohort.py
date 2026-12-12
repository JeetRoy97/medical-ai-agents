"""Portable case loader and review widget. No GPU/model calls on import."""
from pathlib import Path
import hashlib
import html
import json

ROOT=Path(__file__).resolve().parent

def registry():return json.loads((ROOT/'manifest.json').read_text())['cases']
def available_patients():return [c['patient_id'] for c in registry()]
def get_case(patient_id):
 matches=[c for c in registry() if c['patient_id']==str(patient_id)]
 if len(matches)!=1:raise LookupError('No exact hospital ID match; review the prescription rather than guessing.')
 return matches[0]

def load_patient_packet(patient_id,identity_confirmed=False,report_mode='text',note_ids=None,image_id=None):
 if identity_confirmed is not True:raise ValueError('Confirm patient identity before retrieval.')
 if report_mode!='text':raise ValueError('This cohort has original captions, not authored report images. For visual questions select image_id explicitly.')
 case=get_case(patient_id);documents=[]
 selected=[d for d in case['documents'] if (not d.get('context_only') if note_ids is None else d['document_id'] in note_ids)]
 if not selected or (note_ids is not None and set(note_ids)!={d['document_id'] for d in selected}):
  raise ValueError('Requested document IDs are not available for this patient.')
 for item in selected:
  p=ROOT/item['path']
  if hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Source hash mismatch: '+item['document_id'])
  documents.append({k:v for k,v in item.items() if k!='path'}|{'text':p.read_text()})
 documents.append({'document_id':'retrieval_metadata','kind':'retrieval_metadata','source_date':None,
  'text':'Confirmed fictional hospital patient ID: '+str(patient_id),
  'provenance':'Confirmed lookup key, not an identity asserted by the original source.'})
 images=[dict(f,path=str(ROOT/f['path']),composite_assignment=False) for f in case['figures']]
 image_path=None
 if image_id:
  hit=[f for f in images if f['document_id']==image_id]
  if len(hit)!=1:raise LookupError('Image does not belong to this patient.')
  image_path=hit[0]['path']
  if hashlib.sha256(Path(image_path).read_bytes()).hexdigest()!=hit[0]['sha256']:raise ValueError('Image hash mismatch')
 return {'patient_id':case['patient_id'],'display_name':case['name'],'documents':documents,
  'available_xrays':images,  # Existing interface key; includes CT, echo, ECG and biopsy panels.
  'available_images':images,'image_path':image_path,'prescription_image':str(ROOT/case['prescription']['image_path']),
  'scope':case['scope'],'chronology':case['chronology'],'source_pmcid':case['pmcid'],'dataset_root':str(ROOT)}

def load_questions(patient_id=None, profile='common_intake'):
 if profile == 'case_specific':
  get_case(patient_id)  # Require an exact, known case.
  bank=json.loads((ROOT/'questions/clinical_record_understanding_v1/agent_questions.json').read_text())['questions']
  return {q['id']:q for q in bank if q['patient_id']==str(patient_id) and q['input_mode']!='figure_image_only'}
 if profile != 'common_intake':raise ValueError('Unknown question profile.')
 # Answers live separately in evaluation/ and never enter this loader's output.
 return {q['id']:q for q in json.loads((ROOT/'questionnaire.json').read_text())['questions']}

def review_widget():
 import ipywidgets as w
 from IPython.display import display,Image
 cases=registry();patient=w.Dropdown(options=[(c['patient_id']+' | '+c['name']+' | '+c['specialty'],c['patient_id']) for c in cases],description='Patient:',layout=w.Layout(width='98%'))
 doc=w.Dropdown(description='Document:',layout=w.Layout(width='98%'))
 figure=w.Dropdown(description='Figure:',layout=w.Layout(width='98%'))
 text=w.HTML();picture=w.Image();rx=w.Image();caption=w.HTML();attribution=w.HTML();holder={}
 table_selector=w.Dropdown(description='Table:',layout=w.Layout(width='98%'))
 table_output=w.HTML()
 video_selector=w.Dropdown(description='Video:',layout=w.Layout(width='98%'))
 video=w.Video(format='mp4',autoplay=False,loop=False,controls=True)
 video_caption=w.HTML()
 def table_markup(d):
  import re
  content=(ROOT/d['html_path']).read_text()
  content=re.sub(r'<meta[^>]*>|<style>.*?</style>','',content,flags=re.S)
  return '<style>.opd-source-table table{border-collapse:collapse}.opd-source-table td,.opd-source-table th{border:1px solid #bbb;padding:8px;text-align:left}</style><div class="opd-source-table" style="overflow:auto;max-height:550px">'+content+'</div>'
 def show_table(change=None):
  if not holder.get('packet') or table_selector.value is None:return
  d=holder['packet']['documents'][table_selector.value]
  table_output.value=table_markup(d)
 def show_video(change=None):
  if not holder.get('case') or video_selector.value is None:return
  item=holder['case']['supplements'][video_selector.value]
  video.value=(ROOT/item['path']).read_bytes()
  video_caption.value=html.escape(item['caption'])
 def show_doc(change=None):
  if not holder.get('packet') or doc.value is None:return
  d=holder['packet']['documents'][doc.value]
  if d.get('html_path'):
   text.value=table_markup(d);return
  text.value='<h4>'+html.escape(d['document_id'])+'</h4><p>'+html.escape(d['provenance'])+'</p><div style="white-space:pre-wrap;overflow-wrap:anywhere;max-height:550px;overflow:auto">'+html.escape(d['text'])+'</div>'
 def show_figure(change=None):
  if not holder.get('packet') or figure.value is None:return
  f=holder['packet']['available_images'][figure.value]
  picture.value=Path(f['path']).read_bytes();picture.format='jpeg';picture.layout.width='90%';picture.layout.height='auto'
  caption.value='<p><b>Original figure caption:</b> '+html.escape(f['caption'])+'</p>'
 def refresh(change=None):
  # Review mode uses a manually selected case, not an automated identity decision.
  holder.clear();doc.options=[];figure.options=[];table_selector.options=[];video_selector.options=[]
  p=load_patient_packet(patient.value,True);holder['packet']=p;case=get_case(patient.value);holder['case']=case
  rx.value=Path(p['prescription_image']).read_bytes();rx.format='png';rx.layout.width='70%';rx.layout.height='auto'
  attribution.value='<p>'+html.escape(case['source']['citation'])+'<br>License: '+html.escape(case['source']['license_url'])+'</p>'
  doc.options=[(d['document_id']+' | '+d['kind'],i) for i,d in enumerate(p['documents'])]
  figure.options=[(f['document_id'],i) for i,f in enumerate(p['available_images'])]
  table_selector.options=[(d['document_id'],i) for i,d in enumerate(p['documents']) if d.get('html_path')]
  table_selector.disabled=not bool(table_selector.options)
  table_output.value='<p>No tables are present in this case-presentation section.</p>'
  video_selector.options=[(s['id'],i) for i,s in enumerate(case.get('supplements',[])) if s['available'] and s['path'].lower().endswith('.mp4')]
  video_selector.disabled=not bool(video_selector.options)
  video.value=b'';video.layout.display='' if video_selector.options else 'none'
  video_caption.value='No supplementary videos in this case. Other supplementary files, when present, are linked from the case-history HTML.'
  show_doc();show_figure();show_table();show_video()
 table_selector.observe(show_table,names='value');video_selector.observe(show_video,names='value')
 patient.observe(refresh,names='value');doc.observe(show_doc,names='value');figure.observe(show_figure,names='value');refresh()
 tabs=w.Tab(children=[w.VBox([rx]),w.VBox([doc,text]),w.VBox([table_selector,table_output]),w.VBox([figure,picture,caption]),w.VBox([video_selector,video,video_caption])])
 for i,label in enumerate(['OPD visit record','Published records','Tables','Original figures','Echo videos']):tabs.set_title(i,label)
 return w.VBox([w.HTML('<b>Review mode: choose a case to inspect its files.</b>'),patient,attribution,tabs])
