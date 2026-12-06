-- DermaFlow | 00_drop_all.sql  Drops DermaFlow objects only (ignores "does not exist").
BEGIN
  FOR o IN (SELECT object_name, object_type FROM user_objects
             WHERE object_type IN ('VIEW', 'PACKAGE', 'FUNCTION', 'PROCEDURE')
               AND object_name IN ('V_IMAGE_LIBRARY', 'V_SUBJECT_SUMMARY', 'V_CASE_OVERVIEW',
                                   'V_DASHBOARD_STATS', 'DF_API', 'DF_ACTOR', 'DF_TRANSITION_OK')) LOOP
    EXECUTE IMMEDIATE 'DROP ' || o.object_type || ' ' || o.object_name;
  END LOOP;
  FOR t IN (SELECT column_value AS name FROM TABLE(sys.odcivarchar2list(
              'REVIEW_NOTES', 'CASE_ACTIVITIES', 'AGENT_EXECUTIONS', 'AI_ANALYSES', 'CASE_IMAGES',
              'LESION_CASES', 'MODEL_VERSIONS', 'IMAGE_METADATA', 'SKIN_IMAGES', 'RESEARCH_SUBJECTS'))) LOOP
    BEGIN
      EXECUTE IMMEDIATE 'DROP TABLE ' || t.name || ' CASCADE CONSTRAINTS PURGE';
    EXCEPTION WHEN OTHERS THEN IF SQLCODE <> -942 THEN RAISE; END IF;
    END;
  END LOOP;
END;
/
