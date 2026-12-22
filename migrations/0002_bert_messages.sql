-- Per-message cost ledger for Bert (Phase 3.4).
--
-- bert_usage is a per-identity, per-day aggregate: it answers "has this
-- person used their allowance" and nothing else. It cannot answer what a
-- message costs, which model served it, or whether the cache is working,
-- and those are the questions every limit in Phase 4 is derived from.
--
-- One row per turn that reached the model. A turn that never reached it
-- costs nothing and is not recorded.

CREATE TABLE IF NOT EXISTS bert_messages (
    id            {PK},
    ident         TEXT NOT NULL,
    user_id       INTEGER,
    day           TEXT NOT NULL,
    model         TEXT NOT NULL,
    tier          TEXT,
    large         INTEGER NOT NULL DEFAULT 0,
    byok          INTEGER NOT NULL DEFAULT 0,
    tool_calls    INTEGER NOT NULL DEFAULT 0,
    in_tokens     INTEGER NOT NULL DEFAULT 0,
    out_tokens    INTEGER NOT NULL DEFAULT 0,
    cache_write   INTEGER NOT NULL DEFAULT 0,
    cache_read    INTEGER NOT NULL DEFAULT 0,
    cost_usd      REAL,
    seconds       REAL,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_bert_messages_day ON bert_messages(day);
CREATE INDEX IF NOT EXISTS idx_bert_messages_ident ON bert_messages(ident, day);
CREATE INDEX IF NOT EXISTS idx_bert_messages_model ON bert_messages(model, day);
