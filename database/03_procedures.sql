-- =====================================================================
-- DermaFlow | 03_procedures.sql
-- DF_API: the only write path the Case Management MCP server uses.
-- Business rules live here and in the triggers, not in Python.
-- Error codes: -20010 status transition (trigger), -20011 subject mismatch
-- (trigger), -20020.. below.
-- =====================================================================

CREATE OR REPLACE PACKAGE df_api AS
    PROCEDURE create_case (p_subject_id IN VARCHAR2, p_title IN VARCHAR2,
                           p_priority IN VARCHAR2 DEFAULT 'NORMAL', o_case_id OUT NUMBER);
    PROCEDURE attach_image (p_case_id IN NUMBER, p_image_id IN VARCHAR2);
    PROCEDURE set_status (p_case_id IN NUMBER, p_status IN VARCHAR2);
    PROCEDURE save_analysis (p_case_id IN NUMBER, p_image_id IN VARCHAR2, p_model_version_id IN NUMBER,
                             p_fold_used IN NUMBER, p_probability IN NUMBER, p_threshold IN NUMBER,
                             p_percentile IN NUMBER, p_gradcam_path IN VARCHAR2, p_a2a_task_id IN VARCHAR2,
                             o_analysis_id OUT NUMBER);
    PROCEDURE add_note (p_case_id IN NUMBER, p_analysis_id IN NUMBER, p_reviewer IN VARCHAR2,
                        p_decision IN VARCHAR2, p_note IN VARCHAR2, o_note_id OUT NUMBER);
    PROCEDURE log_execution (p_workflow_id IN VARCHAR2, p_a2a_task_id IN VARCHAR2, p_case_id IN NUMBER,
                             p_analysis_id IN NUMBER, p_agent IN VARCHAR2, p_mcp_server IN VARCHAR2,
                             p_tool IN VARCHAR2, p_status IN VARCHAR2, p_duration_ms IN NUMBER,
                             p_detail IN VARCHAR2);
    -- explicit-cursor report (DBMS_OUTPUT): every case of one subject with its latest analysis
    PROCEDURE subject_case_report (p_subject_id IN VARCHAR2);
END df_api;
/

CREATE OR REPLACE PACKAGE BODY df_api AS

    FUNCTION case_status (p_case_id NUMBER) RETURN VARCHAR2 IS
        v_status lesion_cases.status%TYPE;
    BEGIN
        SELECT status INTO v_status FROM lesion_cases WHERE case_id = p_case_id FOR UPDATE;
        RETURN v_status;
    EXCEPTION
        WHEN NO_DATA_FOUND THEN
            RAISE_APPLICATION_ERROR(-20020, 'Case ' || p_case_id || ' not found');
    END case_status;

    PROCEDURE create_case (p_subject_id IN VARCHAR2, p_title IN VARCHAR2,
                           p_priority IN VARCHAR2 DEFAULT 'NORMAL', o_case_id OUT NUMBER) IS
        v_n NUMBER;
    BEGIN
        SELECT COUNT(*) INTO v_n FROM research_subjects WHERE subject_id = p_subject_id;
        IF v_n = 0 THEN
            RAISE_APPLICATION_ERROR(-20021, 'Research subject ' || p_subject_id || ' not found');
        END IF;
        INSERT INTO lesion_cases (subject_id, title, priority, created_by)
        VALUES (p_subject_id, p_title, NVL(UPPER(p_priority), 'NORMAL'), df_actor)
        RETURNING case_id INTO o_case_id;
    END create_case;

    PROCEDURE attach_image (p_case_id IN NUMBER, p_image_id IN VARCHAR2) IS
        v_status lesion_cases.status%TYPE := case_status(p_case_id);
        v_lesion skin_images.lesion_id%TYPE;
        v_site   image_metadata.anatom_site%TYPE;
    BEGIN
        IF v_status = 'CLOSED' THEN
            RAISE_APPLICATION_ERROR(-20022, 'Case is closed; reopen it before attaching images');
        END IF;
        BEGIN
            SELECT i.lesion_id, m.anatom_site INTO v_lesion, v_site
              FROM skin_images i JOIN image_metadata m ON m.image_id = i.image_id
             WHERE i.image_id = p_image_id;
        EXCEPTION
            WHEN NO_DATA_FOUND THEN
                RAISE_APPLICATION_ERROR(-20023, 'Image ' || p_image_id || ' not found');
        END;
        INSERT INTO case_images (case_id, image_id, attached_by) VALUES (p_case_id, p_image_id, df_actor);
        -- the first image sets the case's lesion and site
        UPDATE lesion_cases
           SET lesion_id   = NVL(lesion_id, v_lesion),
               anatom_site = NVL(anatom_site, v_site),
               status      = CASE WHEN status = 'OPEN' THEN 'IMAGE_ATTACHED' ELSE status END
         WHERE case_id = p_case_id;
    EXCEPTION
        WHEN DUP_VAL_ON_INDEX THEN
            RAISE_APPLICATION_ERROR(-20024, 'Image ' || p_image_id || ' is already attached to this case');
    END attach_image;

    PROCEDURE set_status (p_case_id IN NUMBER, p_status IN VARCHAR2) IS
        v_status lesion_cases.status%TYPE := case_status(p_case_id);
    BEGIN
        IF v_status <> UPPER(p_status) THEN
            UPDATE lesion_cases SET status = UPPER(p_status) WHERE case_id = p_case_id;  -- trigger validates
        END IF;
    END set_status;

    PROCEDURE save_analysis (p_case_id IN NUMBER, p_image_id IN VARCHAR2, p_model_version_id IN NUMBER,
                             p_fold_used IN NUMBER, p_probability IN NUMBER, p_threshold IN NUMBER,
                             p_percentile IN NUMBER, p_gradcam_path IN VARCHAR2, p_a2a_task_id IN VARCHAR2,
                             o_analysis_id OUT NUMBER) IS
        v_status lesion_cases.status%TYPE;
        v_n      NUMBER;
    BEGIN
        IF p_case_id IS NOT NULL THEN
            v_status := case_status(p_case_id);
            SELECT COUNT(*) INTO v_n FROM case_images WHERE case_id = p_case_id AND image_id = p_image_id;
            IF v_n = 0 THEN
                RAISE_APPLICATION_ERROR(-20025, 'Image ' || p_image_id || ' is not attached to case ' || p_case_id);
            END IF;
            IF v_status = 'CLOSED' THEN
                RAISE_APPLICATION_ERROR(-20026, 'Case is closed; reopen it before saving an analysis');
            END IF;
            IF v_status <> 'ANALYZING' THEN
                UPDATE lesion_cases SET status = 'ANALYZING' WHERE case_id = p_case_id;
            END IF;
        END IF;
        INSERT INTO ai_analyses (case_id, image_id, model_version_id, fold_used, malignant_probability,
                                 decision_threshold, predicted_class, percentile, gradcam_path,
                                 a2a_task_id, created_by)
        VALUES (p_case_id, p_image_id, p_model_version_id, p_fold_used, p_probability, p_threshold,
                CASE WHEN p_probability >= p_threshold THEN 'malignant' ELSE 'benign' END,
                p_percentile, p_gradcam_path, p_a2a_task_id, df_actor)
        RETURNING analysis_id INTO o_analysis_id;
        IF p_case_id IS NOT NULL THEN
            UPDATE lesion_cases SET status = 'ANALYZED' WHERE case_id = p_case_id;
        END IF;
    END save_analysis;

    PROCEDURE add_note (p_case_id IN NUMBER, p_analysis_id IN NUMBER, p_reviewer IN VARCHAR2,
                        p_decision IN VARCHAR2, p_note IN VARCHAR2, o_note_id OUT NUMBER) IS
        v_status lesion_cases.status%TYPE := case_status(p_case_id);
    BEGIN
        INSERT INTO review_notes (case_id, analysis_id, reviewer, decision, note_text)
        VALUES (p_case_id, p_analysis_id, NVL(p_reviewer, df_actor), UPPER(p_decision), p_note)
        RETURNING note_id INTO o_note_id;
        IF v_status = 'ANALYZED' THEN
            UPDATE lesion_cases SET status = 'IN_REVIEW' WHERE case_id = p_case_id;
        END IF;
    END add_note;

    PROCEDURE log_execution (p_workflow_id IN VARCHAR2, p_a2a_task_id IN VARCHAR2, p_case_id IN NUMBER,
                             p_analysis_id IN NUMBER, p_agent IN VARCHAR2, p_mcp_server IN VARCHAR2,
                             p_tool IN VARCHAR2, p_status IN VARCHAR2, p_duration_ms IN NUMBER,
                             p_detail IN VARCHAR2) IS
    BEGIN
        INSERT INTO agent_executions (workflow_id, a2a_task_id, case_id, analysis_id, agent_name,
                                      mcp_server, tool_name, status, duration_ms, detail)
        VALUES (p_workflow_id, p_a2a_task_id, p_case_id, p_analysis_id, p_agent, p_mcp_server,
                p_tool, UPPER(p_status), p_duration_ms, SUBSTR(p_detail, 1, 4000));
    END log_execution;

    PROCEDURE subject_case_report (p_subject_id IN VARCHAR2) IS
        CURSOR c_cases IS
            SELECT c.case_number, c.title, c.status,
                   (SELECT COUNT(*) FROM case_images ci WHERE ci.case_id = c.case_id) AS n_images,
                   a.predicted_class, a.malignant_probability
              FROM lesion_cases c
              OUTER APPLY (SELECT a1.predicted_class, a1.malignant_probability
                             FROM ai_analyses a1 WHERE a1.case_id = c.case_id
                            ORDER BY a1.analysis_id DESC FETCH FIRST 1 ROW ONLY) a
             WHERE c.subject_id = p_subject_id
             ORDER BY c.case_id;
        r c_cases%ROWTYPE;
        v_count NUMBER := 0;
    BEGIN
        DBMS_OUTPUT.PUT_LINE('Cases for research subject ' || p_subject_id);
        OPEN c_cases;
        LOOP
            FETCH c_cases INTO r;
            EXIT WHEN c_cases%NOTFOUND;
            v_count := v_count + 1;
            DBMS_OUTPUT.PUT_LINE(RPAD(r.case_number, 11) || RPAD(r.status, 16) || LPAD(r.n_images, 3)
                || ' img  ' || NVL(r.predicted_class, '(not analyzed)')
                || NVL2(r.malignant_probability, ' p=' || TO_CHAR(r.malignant_probability, 'FM0.0000'), '')
                || '  ' || r.title);
        END LOOP;
        CLOSE c_cases;
        DBMS_OUTPUT.PUT_LINE(v_count || ' case(s)');
    END subject_case_report;

END df_api;
/
