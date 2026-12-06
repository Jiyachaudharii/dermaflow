-- =====================================================================
-- DermaFlow | run_all.sql  Builds the schema from scratch (DermaFlow objects only).
-- Data is loaded afterwards by scripts/load_dataset.py.
-- =====================================================================
SET ECHO OFF
SET FEEDBACK ON
SET SERVEROUTPUT ON SIZE UNLIMITED
SET DEFINE OFF
SET SQLBLANKLINES ON
WHENEVER SQLERROR EXIT SQL.SQLCODE ROLLBACK

PROMPT === 00 Drop existing DermaFlow objects
@@00_drop_all.sql
PROMPT === 01 Tables
@@01_schema.sql
PROMPT === 02 Functions and triggers
@@02_triggers.sql
PROMPT === 03 DF_API package
@@03_procedures.sql
PROMPT === 04 Views
@@04_views.sql
PROMPT === Compilation check (should list no rows)
SELECT object_type, object_name, status FROM user_objects WHERE status <> 'VALID';
PROMPT === Done
