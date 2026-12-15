# Medical AI Agents Workshop

**15 December 2026 · Ashoka University · MedGemma and Qwen**

[**Open in Google Colab**](https://colab.research.google.com/github/JeetRoy97/medical-ai-agents/blob/main/notebooks/01_hospital_intake_medgemma.ipynb)　•　[**View the Kaggle notebook**](notebooks/02_hospital_intake_kaggle.ipynb)　•　[**Download for Kaggle**](https://raw.githubusercontent.com/JeetRoy97/medical-ai-agents/main/notebooks/02_hospital_intake_kaggle.ipynb)　•　[Kaggle setup](#kaggle-setup)

**[Launch the Streamlit chat in Colab](https://colab.research.google.com/github/JeetRoy97/medical-ai-agents/blob/main/notebooks/03_streamlit_colab.ipynb)** · [Setup and walkthrough](#03--streamlit-intake-chat-in-google-colab) · [UI source](streamlit_ui/)

Choose notebook **01** (Colab) or **02** (Kaggle) for the guided exercises. Choose **03** for the interactive Streamlit app in Colab. All three follow the same hospital visit, from reading a prescription and confirming the patient ID to reviewing eight history questions and preparing a summary for the doctor. Appointments are simulated.

For the follow-up demo in notebooks 01 and 02, run the cells in order, then open **Section 6 → Try the demo**. Choose **Yes**, verify the sample prescription for **90000008** and select **Follow-up visit**. Watch the draft answers appear, wait for validation, then choose **Review / edit answers → Submit form**. Enter the chief complaint to complete the visit.

## Choose your notebook

Open a fresh copy from this page. Saved copies do not update automatically.

### 00 — Starter: Check Your Setup

**Before the workshop.** Check your GPU, Hugging Face credentials, model access, patient-data loading, and a text/image call. Save your readiness report.

[![Open Starter Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeetRoy97/medical-ai-agents/blob/main/notebooks/00_check_your_setup.ipynb)

### 01 — Main: Build a Healthcare Agent System

**During the workshop.** Run the guided exercises and compare prompt outputs, inspect tools and trace the LangGraph workflow.

[![Open Main Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JeetRoy97/medical-ai-agents/blob/main/notebooks/01_hospital_intake_medgemma.ipynb)

### 02 — Hospital intake on Kaggle

[Preview the notebook on GitHub](notebooks/02_hospital_intake_kaggle.ipynb) or [download the Kaggle notebook](https://raw.githubusercontent.com/JeetRoy97/medical-ai-agents/main/notebooks/02_hospital_intake_kaggle.ipynb) and follow the [Kaggle setup steps](#kaggle-setup). This is an alternative to notebook 01.

### 03 — Streamlit intake chat in Google Colab

[Open Streamlit in Colab](https://colab.research.google.com/github/JeetRoy97/medical-ai-agents/blob/main/notebooks/03_streamlit_colab.ipynb) · [View UI source](streamlit_ui/)

Run notebook 03 on its own. It installs Streamlit and loads the workshop workflow automatically. Use only the supplied workshop cases.

1. Open notebook 03 and select **Runtime → Change runtime type → T4 GPU**.
2. Accept the [MedGemma access terms](https://huggingface.co/google/medgemma-2-E4B-it). Add a [Hugging Face read token](https://huggingface.co/settings/tokens) to Colab **Secrets** as `HF_TOKEN` and enable **Notebook access**.
3. Run the setup and launch cells in order. Open the link below the launch cell and keep Colab connected. The first model download may take several minutes.
4. Select **Start intake → Existing patient**, verify sample **90000008**, and choose **Follow-up visit**. Review the history answers and submit today's complaint.
5. Run the **Finish** cell and click **Stop Streamlit** when finished.

If the app link expires, rerun the launch cell to get a new link. This resets the current visit.

## Before the workshop: run the Starter Notebook

1. Create a [Hugging Face account](https://huggingface.co/join) and verify your email.
2. Open [MedGemma 2 E4B](https://huggingface.co/google/medgemma-2-E4B-it), sign in, and complete its access terms. Use this same account for your token.
3. Create a private **Read** token in [HF token settings](https://huggingface.co/settings/tokens). Never put the token in notebook code, GitHub or a chat message.
4. Open the setup notebook above. Choose **File → Save a copy in Drive**.
5. Select **Runtime → Change runtime type → T4 GPU → Save → Connect**. The GPU-check cell must show an actual GPU; free allocation is not guaranteed.
6. Open **Secrets** in Colab's left sidebar (key icon), add `HF_TOKEN`, and enable **Notebook access**.
7. Run the cells from top to bottom. The notebook clones this repository, installs dependencies, verifies the ten-patient data, checks HF downloads and LangGraph, and runs short text and image calls with one 4-bit model.
8. Download the generated readiness JSON report. If a step fails, send the organizer the failed step and error, with credentials removed. The last report cell can save partial results.

**Complete this by 14 December.** Have model access, HF_TOKEN in Secrets, the current notebook, dataset access and a readiness report verified before the session. Allow time to download weights again if your runtime resets. No OpenAI key, paid model API, local GPU or GitHub account is needed to use the public Colab notebook.

[Detailed participant guide with screenshots](https://docs.google.com/document/d/1UjeNdDwSPIpTf0i7qdkD2Q2_7x1NPqzbOoKsLmuPOKU)

## What is available now?

| Item | Status |
|---|---|
| 00 — Starter: Check Your Setup | Included; offline structure, data and helper checks validated |
| Ten-patient dataset and reference answers | Included, with source attribution and checksums |
| 4-bit MedGemma/Qwen text and image checks | Implemented; an actual Colab T4 end-to-end run remains to be completed |
| 01 — Main: Build a Healthcare Agent System | [Open in Colab](https://colab.research.google.com/github/JeetRoy97/medical-ai-agents/blob/main/notebooks/01_hospital_intake_medgemma.ipynb) |
| 02 — Kaggle | Dual-T4 MedGemma and single-GPU Qwen paths included. Live GPU validation pending. |

A successful download of `config.json` verifies model access, **not** successful inference. A completed image call verifies the input/output path, **not** a correct extracted patient ID. The report records these separately. It reports MedGemma readiness only after MedGemma itself has completed the required calls.

## Models

| Notebook choice | Hugging Face model | Access |
|---|---|---|
| MedGemma 2 E4B | `google/medgemma-2-E4B-it` | Accept HAI-DEF access terms on HF first |
| Qwen3-VL 4B | `Qwen/Qwen3-VL-4B-Instruct` | Public model; optional comparison |

Change `MODEL_CHOICE` in the notebook to switch. Both use the same small helper interface and NF4 4-bit loading. MedGemma 2 uses Gemma 4 with Transformers 5.15.0, thinking disabled for setup, and prefix-aware final-answer parsing. E4B means effective 4B, with approximately 8B total parameters including per-layer embeddings; memory use differs from MedGemma 1.5 4B. A real Colab T4 load and inference run remains required. See the [official model card](https://huggingface.co/google/medgemma-2-E4B-it#how-to-use). Load **one model at a time** on a T4; different agents later reuse the loaded model. Weights come from Hugging Face and are not bundled here. A full download can be several GB even when runtime weights are quantized. Resolved model revisions and installed package versions are recorded in each readiness report. Package versions are in `requirements-colab.txt`; keep the runtime's existing CUDA-enabled PyTorch.

## The ten-patient dataset

The current shared cohort comes from **ten openly licensed PubMed Central case reports**, not MIMIC-IV. It covers respiratory, cardiac, renal, neurological, pancreatic, hepatic, infectious and hematological problems, including mixed cases.

- Fictional hospital patient IDs: **90000001–90000010**.
- Fictional names, hospital identity and OPD dates support the teaching story. Prescription fixtures are authored teaching documents, not original prescriptions.
- Clinical narratives, tables, figures and supplementary material are linked to their original published cases. A figure and its caption do not constitute an independent hospital radiology report.
- Patient-specific histories, tables, separate image files, prescription fixtures and combined PDFs are available. The loader verifies source document hashes and requires explicit identity confirmation.
- Some article text describes later investigations, treatment or outcomes. It should not automatically be treated as information available at a patient's first visit. The teaching notebook must select the relevant time scope.
- Question inputs and scoring references live separately. Never add `data/evaluation/` answers to an agent's context. These references are teaching evaluation material, not a validated clinical benchmark.

| Folder or file | Purpose |
|---|---|
| `data/patients/<patient_id>/` | Patient-specific documents, images, PDFs and prescription fixtures |
| `data/manifest.json` | Patient-to-source and asset mapping |
| `data/ATTRIBUTION.txt` | Original authors, source links, CC BY licenses and changes |
| `data/cohort.py` | Retrieval and review helpers |
| `data/questions/clinical_record_understanding_v1/agent_questions.json` | Case-specific Yes/No, MCQ and short-answer prompts |
| `data/evaluation/` | Reference answers, for scoring after generation |
| `data_archive/` | Compressed complete patient dataset; automatically unpacked by setup |
| `data_checksums.json` | Release file sizes and SHA-256 checksums |
| `notebooks/00_check_your_setup.ipynb` | 00 — Starter: Check Your Setup |
| `notebooks/01_hospital_intake_medgemma.ipynb` | Main workshop notebook |
| `notebooks/02_hospital_intake_kaggle.ipynb` | Kaggle edition of the main workshop |
| `data/config/` | Hospital questionnaires, disease reference and department routing |
| `workshop/readiness.py` | Setup checks and interchangeable model wrapper |

Download all files using [the repository ZIP](https://github.com/JeetRoy97/medical-ai-agents/archive/refs/heads/main.zip), or clone:

```bash
git clone https://github.com/JeetRoy97/medical-ai-agents.git
```

Keep the folder structure intact. The notebook fetches the data automatically and unpacks the checksummed archive parts in `data_archive/` into `data/`; a separate Drive mount is not required. For a downloaded repository ZIP, run `python workshop/unpack_data.py` to restore all images/PDFs before using the standalone data helpers.

## Kaggle setup

1. [Download the frozen notebook](https://raw.githubusercontent.com/JeetRoy97/medical-ai-agents/main/notebooks/02_hospital_intake_kaggle.ipynb) and save it as `02_hospital_intake_kaggle.ipynb`. In [Kaggle](https://www.kaggle.com/code), create a private notebook and select **File → Import Notebook** to upload it. Enable Internet and choose GPU T4 ×2 if available.
2. Attach a read token named `HF_TOKEN` in Kaggle Secrets. Accept the MedGemma terms on the same account.
3. Run all cells for MedGemma and case 90000008, or pause at the model and case dropdowns before running the next cells. The notebook downloads the workshop data and settings.
4. Check for language on CUDA 0 and vision on CUDA 1 in Section 1. With one GPU the notebook reduces the MedGemma image budget. Qwen uses one GPU.
5. Review the text output, extracted ID and peak memory in Section 6 before starting the interactive intake. Check the ID against the prescription. Keep the session private and clear outputs before sharing.

## On the workshop day

Open a fresh copy of the [main notebook](https://colab.research.google.com/github/JeetRoy97/medical-ai-agents/blob/main/notebooks/01_hospital_intake_medgemma.ipynb). Select a T4 GPU, enable access to `HF_TOKEN` and choose MedGemma or Qwen in Section 1. Run all cells to load the workshop data and settings automatically. Saved Drive copies do not receive updates.

## Troubleshooting

| Symptom | Action |
|---|---|
| `GPU available: False` | Select a GPU runtime, connect and rerun the GPU check. |
| Missing `HF_TOKEN` | Check exact spelling and Notebook access in Secrets. |
| Invalid token / 401 | Use a valid Read token from the correct account. |
| MedGemma access denied / 403 | Check accepted terms, token permissions and Internet access. |
| Import failure after install | Restart the session and rerun from the top. |
| Out of GPU memory | Release the previous model or restart; use one model and one image. |
| Wrong extracted ID | Inspect the image and model output; execution can work while extraction is wrong. |
| No free GPU available | Ask the organizer about the demonstration backup. |

## Reuse and attribution

Workshop-authored setup code is MIT licensed (see `LICENSE`). Included clinical source material retains the original article licenses, including CC BY 3.0 or 4.0 as listed in `data/ATTRIBUTION.txt` and the manifest. Preserve those credits when sharing. Model licenses are separate and apply when downloading or using their weights. This is a teaching application; its outputs are not intended to direct patient care.
