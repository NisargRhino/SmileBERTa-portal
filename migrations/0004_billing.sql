-- Billing (Phase 5).
--
-- webhook_events exists for idempotency. Stripe retries, and a double-grant
-- of entitlements is a real bug, so every event id is recorded before it is
-- acted on and a repeat is ignored.
--
-- org_invites backs the Lab tier: an admin invites by email, the invitee
-- joins on accepting, and the seat count is checked against the plan.

CREATE TABLE IF NOT EXISTS webhook_events (
    id           {PK},
    provider     TEXT NOT NULL DEFAULT 'stripe',
    event_id     TEXT NOT NULL,
    event_type   TEXT,
    status       TEXT NOT NULL DEFAULT 'processed',
    error        TEXT,
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_webhook_event ON webhook_events(provider, event_id);

CREATE TABLE IF NOT EXISTS org_invites (
    id         {PK},
    org_id     INTEGER NOT NULL,
    email      TEXT NOT NULL,
    token      TEXT NOT NULL,
    invited_by INTEGER,
    accepted_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_org_invite_token ON org_invites(token);
CREATE INDEX IF NOT EXISTS idx_org_invite_org ON org_invites(org_id);

-- Payment state that must survive a provider outage: a failed invoice starts
-- a grace period rather than cutting access off immediately.
CREATE TABLE IF NOT EXISTS billing_events (
    id          {PK},
    user_id     INTEGER,
    org_id      INTEGER,
    kind        TEXT NOT NULL,
    detail      TEXT,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_billing_events_user ON billing_events(user_id, created_at);
