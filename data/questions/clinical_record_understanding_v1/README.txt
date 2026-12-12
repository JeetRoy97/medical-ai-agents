Clinical record understanding — question bank v1
================================================
100 questions, ten per patient: 20 Yes/No/Unknown, 30 MCQ and 50 short answers.
Eight questions per patient use the supplied historical text/tables; one uses an
original figure alone; one asks about the current visit and must not be inferred
from the old record. Ground truth is at evaluation/clinical_record_understanding_v1_reference.json.

The main notebook can select this profile or the earlier common intake template.
Patient-history gaps (medicines/allergies/current symptoms) can become conversation
questions. Uncertain lab/imaging/procedure evidence remains a document or clinician
review issue. Do not ask the patient a clinical-knowledge MCQ.

For each documented answer require a source ID and quotation/table evidence.
For image-only answers, retain the figure ID and mark visual interpretation as
unverified until evaluation/review. Captions and narrative must be withheld in
that condition. These questions extract/compare recorded facts, not new diagnoses.

Scoring: measure answer correctness separately from supporting-evidence validity,
missing-information handling, units/timepoint fidelity and summary propagation.
Short answers need component/meaning review, not exact string comparison. An
answer can be wrong despite containing a quotation from the source. Ground truth
has source-matched quotes but has not had independent clinician adjudication.
No real model answers or errors are prefilled. Case/report ambiguity is retained.
