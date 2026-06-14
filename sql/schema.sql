-- Schema for the deep food-delivery GMV pack (trees/gmv_foodtech_deep.yaml).
--
-- ONE flat, order-grain base table (1 row = 1 order) — NOT normalized — plus a
-- computed VIEW on top of it that (a) enforces base-view discipline (delivered,
-- non-test rows only) and (b) exposes every column under the exact name the pack's
-- measure registry asks for. The engine's PostgresSource points at the VIEW.
--
-- Run with:  psql "$INFERAH_PG_URL" -f sql/schema.sql

DROP VIEW  IF EXISTS gmv_deep_base;
DROP TABLE IF EXISTS orders_clean;

-- ---------------------------------------------------------------------------
-- Flat base table. Raw order grain, INCLUDING rows the base view must drop
-- (is_test = true, status <> 'delivered'), so the discipline really cuts data.
-- ---------------------------------------------------------------------------
CREATE TABLE orders_clean (
    -- dimensions (WHERE axis + rate/mix mechanism dims)
    order_id             bigint        PRIMARY KEY,
    day                  date          NOT NULL,         -- period column
    country              text,
    city                 text,
    cuisine              text,
    channel              text,
    signup_cohort        text,
    order_type           text,
    is_test              boolean       NOT NULL DEFAULT false,
    status               text          NOT NULL DEFAULT 'delivered',

    -- order-grain measure sources
    gmv_usd              numeric(12,2) NOT NULL,         -- = food + delivery + service + small − discount
    food_subtotal        numeric(12,2) NOT NULL,
    delivery_fee         numeric(12,2) NOT NULL,
    service_fee          numeric(12,2) NOT NULL,
    small_order_fee      numeric(12,2) NOT NULL,
    discount             numeric(12,2) NOT NULL DEFAULT 0, -- positive magnitude; the tree applies the − sign
    items_count          integer       NOT NULL,
    is_promo             boolean       NOT NULL DEFAULT false,
    user_id              text,

    -- retention / funnel flags (disjoint helper partition for distinct-count measures)
    is_new               boolean       NOT NULL DEFAULT false,
    is_resurrected       boolean       NOT NULL DEFAULT false,
    is_retained          boolean       NOT NULL DEFAULT false,
    returned_next_period boolean       NOT NULL DEFAULT false
);

CREATE INDEX orders_clean_day_idx       ON orders_clean (day);
CREATE INDEX orders_clean_city_cuis_idx ON orders_clean (city, cuisine);

-- ---------------------------------------------------------------------------
-- Computed base VIEW. This is what the engine reads.
--   * base-view discipline: only delivered, non-test orders
--   * column names match the deep pack's measure registry exactly
--   * distinct-count measures get disjoint helper columns (NULL where the row
--     is not in that partition, so COUNT(DISTINCT ...) counts the right users)
-- ---------------------------------------------------------------------------
CREATE VIEW gmv_deep_base AS
SELECT
    order_id,
    day,
    country,
    city,
    cuisine,
    channel,
    signup_cohort,
    order_type,
    -- sums (extensive)
    gmv_usd,
    food_subtotal             AS food_usd,
    delivery_fee              AS delivery_fee_usd,
    service_fee               AS service_fee_usd,
    small_order_fee           AS small_order_fee_usd,
    discount                  AS discount_usd,
    items_count               AS items,
    (delivery_fee > 0)::int   AS is_paying_delivery,
    is_promo::int             AS is_promo,
    -- distinct user counts (intensive)
    user_id,
    CASE WHEN is_new         THEN user_id END AS new_user_id,
    CASE WHEN is_resurrected THEN user_id END AS resurrected_user_id,
    CASE WHEN is_retained    THEN user_id END AS retained_user_id,
    CASE WHEN is_new         THEN user_id END AS install_user_id,      -- installs ≈ new (FirstOrderConv ~1)
    CASE WHEN is_retained    THEN user_id END AS prev_active_user_id   -- RetentionRate ~1 in this data
FROM orders_clean
WHERE status = 'delivered'
  AND NOT is_test;
