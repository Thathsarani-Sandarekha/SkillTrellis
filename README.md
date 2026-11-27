<div align="center">

# SkillTrellis

### Personalized Learning Recommendation & EdTech Analytics Platform

**Adaptive course ranking · Two connected portals · Learning commerce · AWS**

A full-stack EdTech platform combining skill-aware course recommendations, personalized career pathways, course purchasing, and business analytics, supported by a reproducible machine learning and MLOps pipeline.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-black?logo=nextdotjs&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?logo=postgresql&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-LLM-F55036?style=flat)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containers-2496ED?logo=docker&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-Cloud-FF9900?style=flat)

**[Features](#what-it-does) · [Cloud Architecture](#system-architecture) · [Quickstart](#how-to-run-the-code) · [Evaluation](#evaluation--verification) · [Demo](#end-to-end-demonstration) · [Repository](#repository-structure)**

</div>

## The problem

Online education platforms serve learners with different career goals, knowledge gaps and learning histories. Popularity-based recommendations can overlook individual needs or suggest advanced courses before the learner is ready. Platform owners also need visibility into course demand, revenue and engagement. **SkillTrellis connects personalized learning and EdTech business operations in one platform.**

## Product experience

### Student portal — personalized learning

![SkillTrellis student dashboard](docs/screenshots/student-dashboard.png)

### Owner portal — learning business analytics

![SkillTrellis owner dashboard](docs/screenshots/owner-dashboard.png)

## What it does

| Student experience | Business operations |
| --- | --- |
| Personalized course recommendations and explanations | Revenue, sales history and transaction analytics |
| Career pathways for AI, data, cloud and backend engineering | Learner progress, career interests and skill-gap analysis |
| Skill assessments and prerequisite-aware course discovery | Course catalog performance and completion statistics |
| Course pricing, simulated checkout and purchase history | Best-selling courses and revenue by course |
| Personal learning library, progress and feedback | Recommendation delivery, feedback and purchase attribution |

**Core stack:** Python · NumPy · SciPy · scikit-learn · FastAPI · Groq · Next.js · React · TypeScript · SQLAlchemy · PostgreSQL · MLflow · boto3 · Docker · GitHub Actions · AWS.

## System architecture

<p align="center">
  <img src="docs/architecture/skilltrellis-architecture.png"
       alt="SkillTrellis System Architecture"
       width="100%">
</p>

- **Online serving:** Next.js provides both product portals; FastAPI manages recommendations, learning activity, transactions and analytics. PostgreSQL persists application records.
- **Recommendation engine:** TF-IDF cosine similarity ranks course content against career goals, skill gaps and recent topics. Fixed scoring weights, feedback and prerequisite rules refine eligibility; Groq selects grounded explanations without changing the ranking.
- **Offline ML pipeline:** Item-based collaborative filtering learns course relationships from historical enrollments, with chronological evaluation, popularity fallback, versioned model artifacts and MLflow tracking. Research results are kept separate from live catalog ranking.
- **AWS deployment:** ECR image publishing, ECS Fargate task definitions, ALB routing, RDS connectivity, S3 aggregate export, CloudWatch logging and IAM/Secrets Manager configuration.

## How to run the code

**Prerequisites:** Conda / Python 3.11, Node.js 22, npm and Docker Desktop (for the container stack).

**1. Backend** — From the project root (Windows CMD):

```bat
conda env create -f environment.yml
conda activate skilltrellis_env
copy .env.example .env
cd backend
python -m app.seed_business --apply
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000 --no-access-log
```

For an existing Conda environment, activate it and install `backend/requirements.txt` instead of creating a new environment. The business seeder adds synthetic learners and sales history without duplicating the cohort.

**2. Frontend** — From the project root in another terminal:

```bat
cd frontend
copy .env.local.example .env.local
npm install
npm run dev
```

| Interface | URL |
| --- | --- |
| Student portal | http://localhost:3000/ |
| Owner portal | http://localhost:3000/admin |
| Engineering analytics | http://localhost:3000/engineering |
| API documentation | http://127.0.0.1:8000/docs |
| Readiness check | http://127.0.0.1:8000/ready |

**Docker:** From the project root, start Next.js, FastAPI and PostgreSQL:

```bash
docker compose up --build -d
docker compose exec backend python -m app.seed_business --apply
```

**Configuration**

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | SQLAlchemy database connection; SQLite default, PostgreSQL for containers/RDS |
| `GROQ_API_KEY`, `GROQ_MODEL` | Optional grounded explanation selection |
| `FRONTEND_ORIGINS` | Allowed browser origins |
| `NEXT_PUBLIC_API_BASE_URL` | Frontend API endpoint; `/api/v1` for same-origin cloud routing |

Use private database connectivity, TLS, IAM roles and secret injection for AWS. The current portal switcher is intended for controlled demonstration access; public access requires authentication and role-based authorization. Never commit secrets or learner-level research records.

## End-to-end demonstration

Explore SkillTrellis through the following product demonstrations
and technical walkthroughs.

| Demo | Description | Watch |
|---|---|---|
| End-to-End Product Demo | Student portal, personalized learning and owner dashboard | [▶ Watch Demo](IDEO_1_URL) |
| Personalized Recommendation Engine | Skill-gap scoring, prerequisite filtering and adaptive recommendations | [▶ Watch Demo](VIDEO_2_URL) |
| From Recommendations to Revenue | Course purchasing, revenue tracking and business analytics | [▶ Watch Demo](VIDEO_3_URL) |
| ML, MLOps & AWS Architecture | Model training, evaluation, MLflow and cloud architecture | [▶ Watch Demo](VIDEO_4_URL) |

## Evaluation & verification

The historical enrollment experiment uses a deterministic 5% sample of [MOOCCubeX](https://github.com/THU-KEG/MOOCCubeX): **166,455 sampled learners, 588,285 prepared enrollments**, and a training window containing **131,959 learners, 382,385 enrollments and 2,494 courses**.

| Held-out test metric (K=5) | Popularity | Item-based CF |
| --- | ---: | ---: |
| Precision@5 | 2.1% | **3.8%** |
| Recall@5 | 7.18% | **10.36%** |
| NDCG@5 | 0.06642 | **0.09858** |
| Catalog coverage | 0.68% | **67.60%** |

**48.4% relative improvement in test NDCG@5** over the popularity baseline. Temporal splits, frozen training features and catalog-aware evaluation reduce leakage. These results predict enrollments among training-known courses; 20,125 new-course positives were excluded from the test metric. The public-data model and the live SkillTrellis catalog are evaluated separately. Synthetic business records and simulated purchases support product demonstration, not measured commercial outcomes.

<details><summary>MLflow experiment</summary>

![SkillTrellis MLflow experiment](docs/screenshots/mlflow-experiment.png)

</details>

**61 backend tests passed, 1 opt-in PostgreSQL test skipped** in the latest regression run. Frontend TypeScript and Next.js production build checks were also completed. Run the checks and reproduce the synthetic benchmark from `backend/`:

```bash
python -m pytest -q -rs
python -m evaluation.run
```

To train the historical model, follow the [dataset preparation and training guide](docs/DATA.md). To log an existing trained experiment:

```bash
python -m pip install -r requirements-mlops.txt
python -m integrations.mlflow_tracking --report reports/cf_experiment.json --manifest models/item_cf.manifest.json
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

## Repository structure

```text
SkillTrellis/
├── backend/
│   ├── app/                 # FastAPI, recommender, learning and commerce
│   ├── data/                # Course catalog and synthetic fixtures
│   ├── training/            # Item-CF training and model versioning
│   ├── evaluation/          # Offline recommendation benchmarks
│   ├── integrations/       # MLflow and S3 artifact export
│   ├── reports/             # Evaluation outputs
│   └── tests/               # Regression and integration tests
├── frontend/                # Next.js student, owner and engineering portals
├── infrastructure/aws/      # ECS task definitions and IAM policies
├── scripts/                 # End-to-end workflow verification
├── docs/                    # Architecture, MLOps guides and screenshots
├── .github/workflows/       # CI checks and ECR image publishing
├── docker-compose.yml
├── environment.yml
└── README.md
```
