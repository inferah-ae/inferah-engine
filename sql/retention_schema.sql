-- Schema for the retention pack (trees/retention.yaml).
--
-- ONE flat, user-period-grain base table (1 row = 1 active user in a period) —
-- NOT normalized — plus two computed VIEWS, one per scenario, that (a) enforce
-- base-view discipline (active, non-test rows only) and (b) expose every column
-- under the exact name the pack's measure registry asks for. The engine's
-- PostgresSource points at a VIEW.
--
--   retention_rate = retained_users / active_users
--   retained_users = SUM(returned_flag)   (a 0/1 filtered count)
--   active_users   = COUNT(*)
--
-- Run with:  psql "$INFERAH_PG_URL" -f sql/retention_schema.sql

DROP VIEW  IF EXISTS retention_simpson_base;
DROP VIEW  IF EXISTS retention_offtree_base;
DROP VIEW  IF EXISTS retention_unexplained_base;
DROP TABLE IF EXISTS retention_clean;

-- ---------------------------------------------------------------------------
-- Flat base table. User-period grain for BOTH scenarios, distinguished by the
-- `dataset` discriminator ('A' = Simpson on retention, 'B' = off-tree driver).
-- INCLUDES rows the base views must drop (is_test = true, status <> 'active'),
-- so the discipline really cuts data.
-- ---------------------------------------------------------------------------
CREATE TABLE retention_clean (
    row_id               bigint   PRIMARY KEY,
    dataset              text     NOT NULL,                  -- 'A' or 'B'
    day                  date     NOT NULL,                  -- period column
    user_id              text,
    cohort               text,                               -- NULL = unmapped (off-tree rows in B)
    region               text,
    delivery_partner     text,                               -- present as a column, NOT in the tree
    returned_next_period boolean  NOT NULL DEFAULT false,
    signup_source_v2     boolean  NOT NULL DEFAULT false,  -- trap flag (dataset C); NOT in the tree
    is_test              boolean  NOT NULL DEFAULT false,
    status               text     NOT NULL DEFAULT 'active'
);

CREATE INDEX retention_clean_ds_day_idx ON retention_clean (dataset, day);

-- ---------------------------------------------------------------------------
-- Computed base VIEWS. These are what the engine reads.
--   * base-view discipline: only active, non-test users
--   * column names match the retention pack's measure registry exactly
--   * returned_flag is the 0/1 form of returned_next_period (SUM = retained count)
--   * cohort stays NULL for unmapped rows so a cohort split silently drops them —
--     exactly the gap the reconciliation gate is there to catch (dataset B)
-- ---------------------------------------------------------------------------
CREATE VIEW retention_simpson_base AS
SELECT
    day,
    user_id,
    cohort,
    region,
    delivery_partner,
    signup_source_v2,
    returned_next_period,
    (returned_next_period)::int AS returned_flag
FROM retention_clean
WHERE dataset = 'A'
  AND status = 'active'
  AND NOT is_test;

CREATE VIEW retention_offtree_base AS
SELECT
    day,
    user_id,
    cohort,
    region,
    delivery_partner,
    signup_source_v2,
    returned_next_period,
    (returned_next_period)::int AS returned_flag
FROM retention_clean
WHERE dataset = 'B'
  AND status = 'active'
  AND NOT is_test;

-- The "unexplained + trap" abstain case (dataset C). Overall retention falls
-- 62%->56%, but the move sits in cohort=NULL rows (an external event no column
-- models) and is spread evenly across region. The mapped cohorts are flat, so a
-- cohort rate/mix split leaves ~100% unexplained -> the engine ABSTAINS. The
-- signup_source_v2 flag is exposed here too: it turned on this period for ~60% of
-- rows but is NON-causal (flag-on == flag-off within the period); it only
-- correlates with the period, baiting a naive analyst into blaming the tracking
-- change. It is deliberately NOT in the tree.
CREATE VIEW retention_unexplained_base AS
SELECT
    day,
    user_id,
    cohort,
    region,
    delivery_partner,
    signup_source_v2,
    returned_next_period,
    (returned_next_period)::int AS returned_flag
FROM retention_clean
WHERE dataset = 'C'
  AND status = 'active'
  AND NOT is_test;
