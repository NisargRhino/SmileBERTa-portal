-- Activation and nudge emails (Phase 10.2, Phase 9.3).
--
-- outreach_log exists so "one email, ever, per person per reason" survives a
-- cron that fires twice and a deploy that re-runs the job. A flag derived
-- from timestamps would not: the window that selects somebody stays open for
-- days, so a second run inside it would select them again. The row is the
-- record, and the unique index is what actually enforces the rule.
--
-- The two columns on users are the unsubscribe. The token is a capability so
-- the link works without signing in, because an unsubscribe that needs an
-- account is not an unsubscribe. unsubscribed_at is checked before every
-- selection, not only at send time.

CREATE TABLE IF NOT EXISTS outreach_log (
    id         {PK},
    user_id    INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    detail     TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_outreach_once ON outreach_log(user_id, kind);

ALTER TABLE users ADD COLUMN unsubscribe_token TEXT;
ALTER TABLE users ADD COLUMN unsubscribed_at TIMESTAMP;
