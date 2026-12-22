-- Metering, organisations and subscriptions (Phase 4.4).
--
-- usage_events is the ledger every limit is enforced against. One row per
-- metered call, written after the work succeeds, so a failed call does not
-- consume somebody's allowance.
--
-- subscriptions mirrors the billing provider's state. The period boundary is
-- the subscription anniversary, not the calendar month, which is why
-- current_period_start is stored rather than derived.

CREATE TABLE IF NOT EXISTS orgs (
    id          {PK},
    name        TEXT NOT NULL,
    owner_id    INTEGER,
    seats       INTEGER NOT NULL DEFAULT 1,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS org_members (
    id         {PK},
    org_id     INTEGER NOT NULL,
    user_id    INTEGER NOT NULL,
    role       TEXT NOT NULL DEFAULT 'member',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_org_members ON org_members(org_id, user_id);
CREATE INDEX IF NOT EXISTS idx_org_members_user ON org_members(user_id);

CREATE TABLE IF NOT EXISTS subscriptions (
    id                     {PK},
    user_id                INTEGER,
    org_id                 INTEGER,
    plan                   TEXT NOT NULL DEFAULT 'free',
    status                 TEXT NOT NULL DEFAULT 'active',
    provider               TEXT,
    provider_customer_id   TEXT,
    provider_subscription_id TEXT,
    current_period_start   TIMESTAMP,
    current_period_end     TIMESTAMP,
    cancel_at_period_end   INTEGER NOT NULL DEFAULT 0,
    created_at             TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at             TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_subscriptions_user ON subscriptions(user_id);
CREATE INDEX IF NOT EXISTS idx_subscriptions_org ON subscriptions(org_id);

-- Bought allowance that sits on top of a plan, consumed before it expires.
CREATE TABLE IF NOT EXISTS overage_grants (
    id         {PK},
    user_id    INTEGER,
    org_id     INTEGER,
    resource   TEXT NOT NULL,
    units      INTEGER NOT NULL,
    used       INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_overage_user ON overage_grants(user_id, resource);

CREATE TABLE IF NOT EXISTS usage_events (
    id             {PK},
    user_id        INTEGER,
    org_id         INTEGER,
    ident          TEXT NOT NULL,
    resource       TEXT NOT NULL,
    tool           TEXT,
    units          INTEGER NOT NULL DEFAULT 1,
    cost_estimate  REAL,
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_usage_ident ON usage_events(ident, resource, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_user ON usage_events(user_id, resource, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_org ON usage_events(org_id, resource, created_at);
