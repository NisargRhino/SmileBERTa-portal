-- Public API keys (Phase 4.2 "api_calls_per_month", Phase 10.3).
--
-- The Researcher and Lab tiers have advertised 500 and 5,000 API calls a
-- month since the pricing page shipped. entitlements.API_CALLS existed as a
-- resource with a limit attached and nothing ever consumed it, because no
-- route accepted a key, so the row sat in pricing.UNBUILT.
--
-- Only a hash is stored. A key is shown once, at creation, and never again:
-- if this table leaked, the hashes could not be used to call the API. That is
-- the same reasoning as the password column, and it is why the UI has to be
-- explicit that the value will not be shown a second time.
--
-- `prefix` is the first few characters, kept in clear so a person can tell
-- their keys apart in a list without the server being able to reconstruct
-- any of them.
--
-- revoked_at rather than DELETE: a key that called the API is part of the
-- usage record, and usage_events rows reference work it did. Revoking stops
-- it working and keeps the history.

CREATE TABLE IF NOT EXISTS api_keys (
    id           {PK},
    user_id      INTEGER NOT NULL,
    name         TEXT,
    prefix       TEXT NOT NULL,
    key_hash     TEXT NOT NULL,
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_used_at TIMESTAMP,
    calls        INTEGER NOT NULL DEFAULT 0,
    revoked_at   TIMESTAMP
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash);
CREATE INDEX IF NOT EXISTS idx_api_keys_user ON api_keys(user_id);
