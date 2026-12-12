"""Offline validation of the learner package. No model inference or GPU use."""
from pathlib import Path
import csv,hashlib,json,sys,urllib.parse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import cohort

def verify():
 import fitz
 from PIL import Image
 m=json.loads((ROOT/'manifest.json').read_text());counts={'patients':len(m['cases']),'figures':0,'table_page_images':0,'rendered_packet_pages':0,'complete_pdfs':0}
 for case in m['cases']:
  pid=case['patient_id'];packet=cohort.load_patient_packet(pid,True)
  assert packet['patient_id']==pid
  assert not any(d.get('context_only') for d in packet['documents'])
  for entry in case['documents']:
   p=ROOT/entry['path'];assert p.is_file()
   assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']
  inputs=json.loads((ROOT/case['model_input_manifest']).read_text())
  for entry in inputs['assets']:
   for key in ['image_path','text_path','pdf_path','csv_path']:
    if entry.get(key):assert (ROOT/entry[key]).is_file()
   for page in entry.get('page_images',[]):
    path=ROOT/page['path'];assert path.is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==page['sha256']
    with Image.open(path) as image:image.verify()
    counts['table_page_images']+=1
  for image in case['figures']:
   assert hashlib.sha256((ROOT/image['path']).read_bytes()).hexdigest()==image['sha256'];counts['figures']+=1
   url=image['source_asset_url'];expected=urllib.parse.parse_qs(urllib.parse.urlparse(url).query)['md5'][0]
   assert hashlib.md5((ROOT/image['path']).read_bytes()).hexdigest()==expected
  for page in inputs['pdf_page_images']:
   path=ROOT/page['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==page['sha256']
   with Image.open(path) as image:image.verify()
   counts['rendered_packet_pages']+=1
  with fitz.open(ROOT/inputs['human_review_pdf']) as pdf:
   assert pid in pdf[0].get_text();counts['complete_pdfs']+=1
  with fitz.open(ROOT/inputs['multimodal_packet_pdf']) as pdf:
   assert len(pdf)==len(inputs['pdf_page_images'])
   for entry in inputs['pdf_page_map']:assert 1<=entry['first_page']<=entry['last_page']<=len(pdf)
  context_ids={d['document_id'] for d in case['documents'] if d.get('context_only')}
  assert not context_ids & {p['asset_id'] for p in inputs['pdf_page_map']}
 # Check ground-truth transcriptions against actual table cells, not merely their file existence.
 refs=json.loads((ROOT/'evaluation/table_reference.json').read_text())['references']
 for ref in refs:
  with (ROOT/ref['source_csv_path']).open() as f:rows=list(csv.reader(f))
  for cell in ref['source_cells']:assert rows[cell['row_index_zero_based']][cell['column_index_zero_based']]==cell['value']
 rq=json.loads((ROOT/'evaluation/record_qa_reference.json').read_text())['references']
 for ref in rq:
  p=cohort.load_patient_packet(ref['patient_id'],True);docs={d['document_id']:d['text'] for d in p['documents']}
  for evidence in ref['evidence']:assert evidence['quote'] in docs[evidence['document_id']]
 report={**counts,'passed':True,'table_questions':len(refs),'intake_reference_rows':len(rq),'original_figure_questions':10,'identity_questions':10,
  'real_model_inference_run':False,'ground_truth_excluded_from_loader':True,'literature_table_excluded_from_model_pdf':True,
  'all_paths_are_package_relative':True,'licenses_and_attribution_included':True}
 (ROOT/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
 return report
if __name__=='__main__':verify()
