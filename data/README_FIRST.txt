START HERE — HOSPITAL INTAKE DEMO DATA
=====================================

This is the folder to share with workshop learners. It contains ten patient cases,
portable review/QA helpers and the underlying documents. Model weights are not
included. The previous source-development folders are not needed for reviewing it.

1. Extract the entire ZIP, keeping its folder structure unchanged.
2. Open index.html in a browser to choose a patient and inspect complete PDFs.
3. Open START_HERE.ipynb for patient/document/table/figure dropdowns. Set COHORT
   to the extracted folder path in the first code cell. It needs Python 3.10+.
   Install review dependencies if necessary: pip install -r requirements.txt
   Reviewing files makes no model call. Optional model cells require your already
   loaded WorkshopModel-compatible model.ask interface; they do not load a model.

PATIENT FILES
-------------
patients/<patient_id>/
  prescriptions/  Authored OPD visit-record PNG and PDF, with fixture provenance.
  records/        Published case narrative TXT/HTML/PDF, table exports and captions.
  tables/         Separate source tables in TXT, CSV, HTML, PDF and 216-dpi PNG pages.
  images/         Original published figures, unchanged.
  figure_pdfs/    Each figure in its own caption-free PDF.
  combined/
    patient_complete.pdf  OPD + complete history + tables + figures/captions + PDF
                          supplementary material, where available.
    model_packet.pdf      OPD + history + patient-specific tables + caption-free
                          figures. Literature-comparison table is excluded.
  model_inputs/   Asset manifest, PDF page mapping and 144-dpi rendered packet pages.
  supplemental/   Original echo videos or timeline PDF, where available.
  provenance/     Original article details, license and authors.

Not every patient has every modality or a table. Do not invent missing reports.
The available_xrays compatibility key in cohort.py includes generic figures,
including CT, MRI, ECG, ultrasound/echo, endoscopy and microscopy. There are no
raw EEG waveform files, even where a narrative discusses EEG testing.

MODEL COMPARISON
----------------
A PDF file is not automatically a supported input to the current model.ask wrapper.
It accepts an image path. Use the provided PDF-page images and explicitly select
pages, or extend the wrapper to accept multiple images. Do not claim a whole-PDF
run if only one page was supplied. No pages should be silently truncated.

Keep the input condition fixed when comparing MedGemma and Qwen:
- Text-only: selected narrative/table text.
- Table image-only: table page image(s), with no extracted text or CSV.
- Figure image-only: original pixels, with no captions, narrative or article title.
- Full multimodal packet: documented PDF pages and/or text. Its narrative can
  describe the images, so this is not an independent image-only test.
See evaluation_conditions.json. Log the actual model/prompt version, asset hashes,
page selection, raw responses, missing evidence and uncertainty. No performance
numbers or deliberate model mistakes are prefilled. Reading quality remains to
be tested; image resolution, context size and wrapper behavior can affect it.

QUESTIONS AND ANSWERS
---------------------
questionnaire.json: nine intake fields; 90 reference rows across ten patients.
visual_questions.json: ten figure-identification questions.
questions/table_questions.json: twelve table-reading questions, including units,
dates/columns, MCQ and Yes/No answers.
questions/identity_questions.json: ten OPD-ID extraction tasks.
evaluation/: reference answers for checking outputs. This is NOT model input.
cohort.py and record_qa.py never load these evaluation reference files.
Keep today's symptoms for the patient conversation; do not reuse old complaints.
An absent allergy entry is unknown, not "no allergies". Some sources explicitly
report no prior medication; preserve the difference between negative and absent.
Reference answers are curated from the sources, not independently clinician-rated.

ORIGIN AND SHARING
------------------
All ten source articles are public, CC BY-licensed published case reports. Original
licenses/author attribution are included in ATTRIBUTION.txt and provenance/.
Eight article XML files specify CC BY 4.0; two specify CC BY 3.0. Retain attribution,
license links and adaptation notices when sharing. Original selected figure and
supplementary bytes were verified against official PMC cloud MD5s. New teaching
wrappers/code are offered under CC BY 4.0; source assets retain their own licenses.

Names, hospital IDs and OPD wrapper dates are fictional. OPD records are authored
previous-visit references, not original prescriptions or new treatment orders.
Clinical narratives and figures belong to their same published patient case.
These are not original EHR discharge summaries or BHC annotations. Published
sources may themselves contain errors; source_quality_notes.json records items
requiring review. No source values were silently corrected.

One table compares other literature cases; it is labelled context_only, retained
for human review and excluded from the default model input. No credentialed
MIMIC notes or MIMIC-CXR files are in this package.

Source: NIH NLM NCBI PubMed Central (PMC), retrieved 10 December 2026. This is a
dated snapshot, not necessarily the latest/most accurate article content. No
NIH/PMC endorsement is implied. Actual MedGemma/Qwen tests and independent
clinician validation remain pending. Run python verify_dataset.py to check files.

NEW: CASE-SPECIFIC CLINICAL QUESTION BANK
---------------------------------------
questions/clinical_record_understanding_v1/review_questions.html lists all 100
questions without answers. agent_questions.json is the agent-facing input; the
reference file is evaluation/clinical_record_understanding_v1_reference.json.
There are 20 Yes/No/Unknown, 30 MCQ and 50 short-answer questions. Per patient,
eight use records/tables, one requires an original image-only call and one must
be asked of the patient about the current visit. The main workshop notebook
uses this profile by default. The portable review notebook also selects it;
record_qa.run_record_qa(..., question_profile='case_specific') uses it directly.
The older common intake questionnaire remains available as common_intake.
Clinical/reference review is still pending; source quote matching is not a claim
of independent medical validity or a guarantee of model interpretation.
