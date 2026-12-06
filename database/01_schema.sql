-- =====================================================================
-- DermaFlow | 01_schema.sql
-- Tables, keys, checks and indexes.
-- Research subjects are pseudonymous SIIM-ISIC 2020 patient IDs, not real
-- patients. No names, contact details or other personal identifiers exist.
-- =====================================================================

-- Pseudonymous research subjects (one per SIIM-ISIC patient_id)
CREATE TABLE research_subjects (
    subject_id      VARCHAR2(20)  CONSTRAINT pk_subjects PRIMARY KEY,   -- e.g. IP_7279968
    sex             VARCHAR2(10)  DEFAULT 'unknown' NOT NULL
                    CONSTRAINT ck_subjects_sex CHECK (sex IN ('male', 'female', 'unknown')),
    dataset_source  VARCHAR2(40)  DEFAULT 'SIIM-ISIC 2020' NOT NULL,
    created_at      TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL
);

-- Dataset images (served from the ISIC Archive by URL; never stored locally)
CREATE TABLE skin_images (
    image_id            VARCHAR2(20)   CONSTRAINT pk_images PRIMARY KEY, -- e.g. ISIC_2637011
    subject_id          VARCHAR2(20)   NOT NULL
                        CONSTRAINT fk_images_subject REFERENCES research_subjects (subject_id),
    lesion_id           VARCHAR2(20),                                    -- ISIC Archive lesion_id
    dataset_source      VARCHAR2(40)   DEFAULT 'SIIM-ISIC 2020' NOT NULL,
    cv_fold             NUMBER(1)      NOT NULL CONSTRAINT ck_images_fold CHECK (cv_fold BETWEEN 0 AND 4),
    thumbnail_url       VARCHAR2(400),
    image_url           VARCHAR2(400),
    license             VARCHAR2(40),
    attribution         VARCHAR2(400),
    -- ground truth: research use only, exposed through a restricted MCP tool
    gt_diagnosis        VARCHAR2(60),
    gt_benign_malignant VARCHAR2(10)   CONSTRAINT ck_images_bm CHECK (gt_benign_malignant IN ('benign', 'malignant')),
    gt_target           NUMBER(1)      CONSTRAINT ck_images_target CHECK (gt_target IN (0, 1))
);
CREATE INDEX ix_images_subject ON skin_images (subject_id);
CREATE INDEX ix_images_lesion  ON skin_images (lesion_id);

-- Per-image metadata (age can differ between a subject's images)
CREATE TABLE image_metadata (
    image_id      VARCHAR2(20)  CONSTRAINT pk_image_metadata PRIMARY KEY
                  CONSTRAINT fk_metadata_image REFERENCES skin_images (image_id) ON DELETE CASCADE,
    sex           VARCHAR2(10)  DEFAULT 'unknown' NOT NULL
                  CONSTRAINT ck_metadata_sex CHECK (sex IN ('male', 'female', 'unknown')),
    age_approx    NUMBER(3),
    anatom_site   VARCHAR2(30)  DEFAULT 'unknown' NOT NULL
);
CREATE INDEX ix_metadata_site ON image_metadata (anatom_site);

-- Model registry
CREATE TABLE model_versions (
    model_version_id NUMBER GENERATED ALWAYS AS IDENTITY CONSTRAINT pk_model_versions PRIMARY KEY,
    model_name       VARCHAR2(60)  NOT NULL,
    version          VARCHAR2(20)  NOT NULL,
    architecture     VARCHAR2(200) NOT NULL,
    oof_auc          NUMBER(6,4),
    fold_auc_mean    NUMBER(6,4),
    fold_auc_std     NUMBER(6,4),
    artifact_path    VARCHAR2(400),
    model_card       CLOB CONSTRAINT ck_model_card_json CHECK (model_card IS JSON),
    is_active        CHAR(1) DEFAULT 'N' NOT NULL CONSTRAINT ck_model_active CHECK (is_active IN ('Y', 'N')),
    created_at       TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL,
    CONSTRAINT uq_model_versions UNIQUE (model_name, version)
);

-- Lesion cases (the CRM "record")
CREATE TABLE lesion_cases (
    case_id      NUMBER GENERATED ALWAYS AS IDENTITY CONSTRAINT pk_cases PRIMARY KEY,
    case_number  VARCHAR2(12)   CONSTRAINT uq_cases_number UNIQUE,      -- DF-000001, set by trigger
    subject_id   VARCHAR2(20)   NOT NULL
                 CONSTRAINT fk_cases_subject REFERENCES research_subjects (subject_id),
    title        VARCHAR2(200)  NOT NULL,
    lesion_id    VARCHAR2(20),
    anatom_site  VARCHAR2(30),
    priority     VARCHAR2(10)   DEFAULT 'NORMAL' NOT NULL
                 CONSTRAINT ck_cases_priority CHECK (priority IN ('LOW', 'NORMAL', 'HIGH')),
    status       VARCHAR2(20)   DEFAULT 'OPEN' NOT NULL
                 CONSTRAINT ck_cases_status CHECK (status IN
                   ('OPEN', 'IMAGE_ATTACHED', 'ANALYZING', 'ANALYZED', 'IN_REVIEW', 'CLOSED')),
    created_by   VARCHAR2(100)  NOT NULL,
    created_at   TIMESTAMP      DEFAULT SYSTIMESTAMP NOT NULL,
    updated_at   TIMESTAMP      DEFAULT SYSTIMESTAMP NOT NULL
);
CREATE INDEX ix_cases_subject ON lesion_cases (subject_id);
CREATE INDEX ix_cases_status  ON lesion_cases (status);

-- Images attached to a case (a case can hold several images of one lesion)
CREATE TABLE case_images (
    case_id      NUMBER        NOT NULL CONSTRAINT fk_case_images_case REFERENCES lesion_cases (case_id) ON DELETE CASCADE,
    image_id     VARCHAR2(20)  NOT NULL CONSTRAINT fk_case_images_image REFERENCES skin_images (image_id),
    attached_by  VARCHAR2(100) NOT NULL,
    attached_at  TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL,
    CONSTRAINT pk_case_images PRIMARY KEY (case_id, image_id)
);
CREATE INDEX ix_case_images_image ON case_images (image_id);

-- AI analysis results
CREATE TABLE ai_analyses (
    analysis_id           NUMBER GENERATED ALWAYS AS IDENTITY CONSTRAINT pk_analyses PRIMARY KEY,
    case_id               NUMBER       CONSTRAINT fk_analyses_case REFERENCES lesion_cases (case_id) ON DELETE CASCADE,
    image_id              VARCHAR2(20) NOT NULL CONSTRAINT fk_analyses_image REFERENCES skin_images (image_id),
    model_version_id      NUMBER       NOT NULL CONSTRAINT fk_analyses_model REFERENCES model_versions (model_version_id),
    fold_used             NUMBER(1),   -- fold model used (NULL = 5-model ensemble)
    malignant_probability NUMBER(7,6)  NOT NULL CONSTRAINT ck_analyses_prob CHECK (malignant_probability BETWEEN 0 AND 1),
    decision_threshold    NUMBER(7,6)  NOT NULL,
    predicted_class       VARCHAR2(10) NOT NULL CONSTRAINT ck_analyses_class CHECK (predicted_class IN ('benign', 'malignant')),
    percentile            NUMBER(5,2),
    gradcam_path          VARCHAR2(400),
    a2a_task_id           VARCHAR2(64),
    created_by            VARCHAR2(100) NOT NULL,
    created_at            TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL
);
CREATE INDEX ix_analyses_case  ON ai_analyses (case_id);
CREATE INDEX ix_analyses_image ON ai_analyses (image_id);

-- One row per agent step (A2A task) in a workflow
CREATE TABLE agent_executions (
    execution_id  NUMBER GENERATED ALWAYS AS IDENTITY CONSTRAINT pk_agent_exec PRIMARY KEY,
    workflow_id   VARCHAR2(64)   NOT NULL,        -- groups the steps of one "Analyze" run
    a2a_task_id   VARCHAR2(64),
    case_id       NUMBER         CONSTRAINT fk_agent_exec_case REFERENCES lesion_cases (case_id) ON DELETE CASCADE,
    analysis_id   NUMBER         CONSTRAINT fk_agent_exec_analysis REFERENCES ai_analyses (analysis_id) ON DELETE SET NULL,
    agent_name    VARCHAR2(60)   NOT NULL,
    mcp_server    VARCHAR2(60),
    tool_name     VARCHAR2(60),
    status        VARCHAR2(12)   NOT NULL CONSTRAINT ck_agent_exec_status CHECK (status IN ('COMPLETED', 'FAILED', 'DENIED')),
    duration_ms   NUMBER(10,1),
    detail        VARCHAR2(4000),
    created_at    TIMESTAMP      DEFAULT SYSTIMESTAMP NOT NULL
);
CREATE INDEX ix_agent_exec_workflow ON agent_executions (workflow_id);
CREATE INDEX ix_agent_exec_case     ON agent_executions (case_id);

-- Case history (written by triggers)
CREATE TABLE case_activities (
    activity_id    NUMBER GENERATED ALWAYS AS IDENTITY CONSTRAINT pk_activities PRIMARY KEY,
    case_id        NUMBER        NOT NULL CONSTRAINT fk_activities_case REFERENCES lesion_cases (case_id) ON DELETE CASCADE,
    activity_type  VARCHAR2(20)  NOT NULL CONSTRAINT ck_activities_type CHECK (activity_type IN
                     ('CREATED', 'IMAGE_ATTACHED', 'STATUS_CHANGE', 'ANALYSIS_SAVED', 'NOTE_ADDED')),
    old_status     VARCHAR2(20),
    new_status     VARCHAR2(20),
    detail         VARCHAR2(1000),
    actor          VARCHAR2(100) NOT NULL,
    created_at     TIMESTAMP     DEFAULT SYSTIMESTAMP NOT NULL
);
CREATE INDEX ix_activities_case ON case_activities (case_id, created_at);

-- Human reviewer notes and decisions
CREATE TABLE review_notes (
    note_id      NUMBER GENERATED ALWAYS AS IDENTITY CONSTRAINT pk_review_notes PRIMARY KEY,
    case_id      NUMBER         NOT NULL CONSTRAINT fk_notes_case REFERENCES lesion_cases (case_id) ON DELETE CASCADE,
    analysis_id  NUMBER         CONSTRAINT fk_notes_analysis REFERENCES ai_analyses (analysis_id) ON DELETE SET NULL,
    reviewer     VARCHAR2(100)  NOT NULL,
    decision     VARCHAR2(20)   CONSTRAINT ck_notes_decision CHECK (decision IN ('AGREE', 'DISAGREE', 'NEEDS_FOLLOWUP')),
    note_text    VARCHAR2(2000) NOT NULL,
    created_at   TIMESTAMP      DEFAULT SYSTIMESTAMP NOT NULL
);
CREATE INDEX ix_notes_case ON review_notes (case_id);
