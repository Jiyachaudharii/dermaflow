-- =====================================================================
-- DermaFlow | 02_triggers.sql
-- Helper functions and triggers. Every case-history row is written here,
-- so no code path (app, MCP server, SQL client) can skip the audit trail.
-- The acting user/agent is read from CLIENT_IDENTIFIER, which the MCP
-- servers set on each connection (e.g. 'CaseManagementAgent').
-- =====================================================================

CREATE OR REPLACE FUNCTION df_actor RETURN VARCHAR2 IS
BEGIN
    RETURN NVL(SYS_CONTEXT('USERENV', 'CLIENT_IDENTIFIER'), 'system');
END df_actor;
/

-- Allowed case status transitions (the case workflow)
CREATE OR REPLACE FUNCTION df_transition_ok (p_old VARCHAR2, p_new VARCHAR2) RETURN BOOLEAN IS
BEGIN
    RETURN p_old || '>' || p_new IN (
        'OPEN>IMAGE_ATTACHED',      'OPEN>CLOSED',
        'IMAGE_ATTACHED>ANALYZING', 'IMAGE_ATTACHED>CLOSED',
        'ANALYZING>ANALYZED',       'ANALYZING>IMAGE_ATTACHED',   -- failure rollback
        'ANALYZED>IN_REVIEW',       'ANALYZED>ANALYZING',         -- re-run
        'ANALYZED>CLOSED',
        'IN_REVIEW>CLOSED',         'IN_REVIEW>ANALYZING',
        'CLOSED>IN_REVIEW');                                      -- reopen
END df_transition_ok;
/

-- Case number + timestamps; reject invalid status transitions
CREATE OR REPLACE TRIGGER trg_cases_biu
BEFORE INSERT OR UPDATE ON lesion_cases
FOR EACH ROW
BEGIN
    IF INSERTING THEN
        :NEW.case_number := 'DF-' || LPAD(:NEW.case_id, 6, '0');
        :NEW.status      := 'OPEN';
        :NEW.created_by  := NVL(:NEW.created_by, df_actor);
        :NEW.created_at  := SYSTIMESTAMP;
    ELSIF UPDATING('status') AND :OLD.status <> :NEW.status THEN
        IF NOT df_transition_ok(:OLD.status, :NEW.status) THEN
            RAISE_APPLICATION_ERROR(-20010,
                'Invalid case status change: ' || :OLD.status || ' -> ' || :NEW.status);
        END IF;
    END IF;
    :NEW.updated_at := SYSTIMESTAMP;
END;
/

-- History: case created / status changed
CREATE OR REPLACE TRIGGER trg_cases_aiu
AFTER INSERT OR UPDATE OF status ON lesion_cases
FOR EACH ROW
BEGIN
    IF INSERTING THEN
        INSERT INTO case_activities (case_id, activity_type, new_status, detail, actor)
        VALUES (:NEW.case_id, 'CREATED', :NEW.status,
                'Case ' || :NEW.case_number || ' opened for subject ' || :NEW.subject_id, df_actor);
    ELSIF :OLD.status <> :NEW.status THEN
        INSERT INTO case_activities (case_id, activity_type, old_status, new_status, actor)
        VALUES (:NEW.case_id, 'STATUS_CHANGE', :OLD.status, :NEW.status, df_actor);
    END IF;
END;
/

-- An attached image must belong to the case's subject
CREATE OR REPLACE TRIGGER trg_case_images_bi
BEFORE INSERT ON case_images
FOR EACH ROW
DECLARE
    v_case_subject  lesion_cases.subject_id%TYPE;
    v_image_subject skin_images.subject_id%TYPE;
BEGIN
    SELECT subject_id INTO v_case_subject  FROM lesion_cases WHERE case_id  = :NEW.case_id;
    SELECT subject_id INTO v_image_subject FROM skin_images  WHERE image_id = :NEW.image_id;
    IF v_case_subject <> v_image_subject THEN
        RAISE_APPLICATION_ERROR(-20011, 'Image ' || :NEW.image_id || ' belongs to subject '
            || v_image_subject || ', not to the case subject ' || v_case_subject);
    END IF;
    :NEW.attached_by := NVL(:NEW.attached_by, df_actor);
END;
/

CREATE OR REPLACE TRIGGER trg_case_images_ai
AFTER INSERT ON case_images
FOR EACH ROW
BEGIN
    INSERT INTO case_activities (case_id, activity_type, detail, actor)
    VALUES (:NEW.case_id, 'IMAGE_ATTACHED', 'Image ' || :NEW.image_id || ' attached', df_actor);
END;
/

-- History: analysis saved
CREATE OR REPLACE TRIGGER trg_analyses_ai
AFTER INSERT ON ai_analyses
FOR EACH ROW
WHEN (NEW.case_id IS NOT NULL)
BEGIN
    INSERT INTO case_activities (case_id, activity_type, detail, actor)
    VALUES (:NEW.case_id, 'ANALYSIS_SAVED',
            'Analysis #' || :NEW.analysis_id || ' on ' || :NEW.image_id || ': ' || :NEW.predicted_class
            || ' (p=' || TO_CHAR(:NEW.malignant_probability, 'FM0.0000') || ')', df_actor);
END;
/

-- History: reviewer note
CREATE OR REPLACE TRIGGER trg_notes_ai
AFTER INSERT ON review_notes
FOR EACH ROW
BEGIN
    INSERT INTO case_activities (case_id, activity_type, detail, actor)
    VALUES (:NEW.case_id, 'NOTE_ADDED',
            NVL2(:NEW.decision, :NEW.decision || ': ', '') || SUBSTR(:NEW.note_text, 1, 300), :NEW.reviewer);
END;
/
