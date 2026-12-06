-- =====================================================================
-- DermaFlow | 04_views.sql   Read models for the dashboard and MCP servers
-- =====================================================================
CREATE OR REPLACE VIEW v_image_library AS
SELECT i.image_id, i.subject_id, i.lesion_id, i.dataset_source, i.cv_fold,
       m.sex, m.age_approx, m.anatom_site, i.thumbnail_url, i.image_url, i.license, i.attribution
  FROM skin_images i JOIN image_metadata m ON m.image_id = i.image_id;

CREATE OR REPLACE VIEW v_subject_summary AS
SELECT s.subject_id, s.sex, s.dataset_source,
       COUNT(DISTINCT i.image_id)  AS n_images,
       COUNT(DISTINCT i.lesion_id) AS n_lesions,
       MIN(m.age_approx) AS age_min, MAX(m.age_approx) AS age_max,
       (SELECT COUNT(*) FROM lesion_cases c WHERE c.subject_id = s.subject_id) AS n_cases
  FROM research_subjects s
  LEFT JOIN skin_images i    ON i.subject_id = s.subject_id
  LEFT JOIN image_metadata m ON m.image_id = i.image_id
 GROUP BY s.subject_id, s.sex, s.dataset_source;

CREATE OR REPLACE VIEW v_case_overview AS
SELECT c.case_id, c.case_number, c.subject_id, c.title, c.lesion_id, c.anatom_site, c.priority,
       c.status, c.created_by, c.created_at, c.updated_at,
       (SELECT COUNT(*) FROM case_images ci WHERE ci.case_id = c.case_id) AS n_images,
       (SELECT COUNT(*) FROM ai_analyses a WHERE a.case_id = c.case_id) AS n_analyses,
       la.predicted_class AS latest_class, la.malignant_probability AS latest_probability,
       la.created_at AS latest_analysis_at
  FROM lesion_cases c
  OUTER APPLY (SELECT a.predicted_class, a.malignant_probability, a.created_at
                 FROM ai_analyses a WHERE a.case_id = c.case_id
                ORDER BY a.analysis_id DESC FETCH FIRST 1 ROW ONLY) la;

CREATE OR REPLACE VIEW v_dashboard_stats AS
SELECT (SELECT COUNT(*) FROM research_subjects) AS subjects,
       (SELECT COUNT(*) FROM skin_images)       AS images,
       (SELECT COUNT(*) FROM lesion_cases)      AS cases,
       (SELECT COUNT(*) FROM lesion_cases WHERE status IN ('ANALYZED', 'IN_REVIEW')) AS pending_review,
       (SELECT COUNT(DISTINCT image_id) FROM ai_analyses) AS images_analyzed,
       (SELECT COUNT(*) FROM ai_analyses)       AS analyses,
       (SELECT COUNT(*) FROM agent_executions)  AS agent_steps
  FROM dual;
