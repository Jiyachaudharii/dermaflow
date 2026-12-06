# DermaFlow

AI-powered skin lesion case management and analysis platform (research prototype).
It builds on the multi-agent MCP + A2A melanoma study (SIIM-ISIC 2020).

Research and education only. DermaFlow is not a medical device and does not diagnose.

## Run it (any laptop: macOS, Windows or Linux)

You need **[Docker Desktop](https://www.docker.com/products/docker-desktop/)** (or Docker Engine on Linux),
about **4 GB of free memory** for Docker, about **6 GB of disk**, and an internet connection (lesion images
are streamed from the ISIC Archive). Works on Intel/AMD and Apple Silicon.

```bash
git clone https://github.com/Jiyachaudharii/dermaflow.git
cd dermaflow
docker compose up --build
```

Open **http://localhost:5051** when the log says `Running on all addresses (0.0.0.0)`.

- **First start: about 5 to 10 minutes** (the app image is about 2 GB, Oracle about 2.3 GB). Docker downloads Oracle and builds the app, Oracle creates
  its database, then DermaFlow builds the schema and loads the metadata for 33,126 images.
- **Later starts: about 30 seconds.** Stop with `Ctrl+C`; start again with `docker compose up`.
  Your cases are kept in a Docker volume.
- **Start over** (deletes all cases): `docker compose down -v`, then `docker compose up --build`.
- **Port already in use?** Copy `.env.example` to `.env` and change `DERMAFLOW_WEB_PORT` or `DERMAFLOW_DB_PORT`.

Try it: open **Image library**, pick an image, click **New case with this image**, then **Analyze**
on the case page. You'll see the four agent steps run live, then the result and Grad-CAM heatmap.

## Architecture

| Layer | What | Where |
|---|---|---|
| CRM web app | Dashboard, research profiles, cases, image library, AI analysis, activity history, reports | `web/` (`run_web.py`, port 5051) |
| MCP | Dataset, Image Analysis and Case Management servers (23 tools) | `mcp_servers/` |
| A2A | Coordinator (`workflow.py`) + DataAgent, ImageAnalysisAgent, CaseManagementAgent | `agents/` |
| AI engine | EfficientNet-B0 (5 fold models), Grad-CAM | `dermaflow_core/inference.py`, `models/` |
| Database | Oracle 23ai Free, PL/SQL package `DF_API`, triggers, views | `database/` |

**Images are not stored locally.** DermaFlow fetches each SIIM-ISIC image from the
[ISIC Archive](https://www.isic-archive.com) into memory when it needs one. The repo
holds only metadata CSVs and the trained models.

**Leakage-safe scoring.** A dataset image is scored by the fold model that never saw
its patient, the same rule behind the study's out-of-fold AUC of 0.8865.

## The Analyze workflow

Clicking **Analyze** on a case sends it to the Coordinator. The Coordinator finds the agents
through their Agent Cards and runs four A2A tasks in order: CaseManagementAgent `start_analysis`,
DataAgent `gather_image_context`, ImageAnalysisAgent `analyze_image` (preprocess, classify, Grad-CAM),
then CaseManagementAgent `record_analysis`. Each task reports submitted, working and then
completed or failed. Every step is written to `AGENT_EXECUTIONS` (with A2A task id, MCP calls and
timings), and the case page shows the steps live. Each agent can only call the MCP tools on its
own list; any other request is refused as DENIED. If a step fails, the case goes back to its
earlier status.

## MCP tools

- **Dataset server:** `search_images`, `get_image_metadata`, `get_subject_profile`,
  `get_lesion_history`, `get_ground_truth` (restricted: only with
  `DERMAFLOW_ALLOW_GROUND_TRUTH=1`)
- **Image analysis server:** `preprocess_image`, `classify_skin_lesion`,
  `generate_gradcam`, `get_model_information`, `compare_predictions`
- **Case management server:** `create_research_case`, `attach_image_to_case`,
  `get_case_details`, `save_analysis_result`, `update_case_status`,
  `add_reviewer_note`, `get_case_activity_history`, `log_agent_execution`

The study's benchmark tools (`dataset_stats`, `query_metadata`, `get_patient_lesions`,
`predict_lesion`, `patient_outlier_score`) are kept, so the original evaluation still runs.

## Development setup (without the app container)

Needs Python 3.12 or newer and Docker (for the database only).

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate      Windows: .venv\Scripts\activate
pip install -r requirements.txt
docker compose up -d oracle          # database only, on localhost:1522
python scripts/setup_db.py           # schema + data (waits for Oracle; safe to re-run)
python run_web.py                    # starts the 3 agents + http://localhost:5051
```

Tests and experiments (database running):

```bash
python tests/test_mcp_servers.py     # 27 end-to-end MCP checks
python tests/test_workflow.py        # 14 checks: A2A Analyze workflow + access control
python eval/run_eval.py --router rules   # 95-question agent benchmark from the study
python eval/experiments.py           # E1–E4 -> results/experiments.json (shown on Reports)
```

Inside Docker, the same commands run with `docker compose exec app python tests/test_workflow.py`.

## Results

`results/experiments.json` holds the E1–E4 results shown on the Reports page:

- **E1:** EfficientNet-B0 out-of-fold ROC-AUC 0.8865 (95% CI 0.873–0.900, patient bootstrap),
  PR-AUC 0.182; metadata-only baseline 0.742.
- **E2 vs E3:** single agent vs Coordinator + 3 A2A agents on the same 40 images: both 100% task
  completion, identical predictions, median 881 ms vs 935 ms per case.
- **E4:** both pass every persistence and injected-failure check; only the multi-agent version logs
  each step with its A2A task id; 47 of 47 forbidden tool requests were denied.

## Models

`kaggle/train_save_models.py` was run on Kaggle (notebook `dermaflow-train-save-models`)
and saved the 5 fold models in `models/models/` (about 8 MB each, fp16). Their out-of-fold
predictions are byte-identical to the study's.

## Data and license

SIIM-ISIC 2020 Challenge data, International Skin Imaging Collaboration (ISIC)
(Rotemberg et al., *Scientific Data* 8, 34, 2021). The images are licensed per image under
CC-BY or CC-BY-NC; DermaFlow shows each image's license and attribution. The metadata files
in `data/` and the models trained on this data are for **non-commercial research use only**.
The code is MIT-licensed; see [LICENSE](LICENSE) for what it does and doesn't cover.

## Authors

Jiyaben Chaudhari and Dr. Avimanyou Vatsa, Fairleigh Dickinson University.
