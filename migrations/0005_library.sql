-- Phase 8: conversation history, saved prompts, projects and storage accounting.
--
-- Until now a Bert conversation lived in sessionStorage and was gone when the
-- tab closed. These tables make a conversation, a saved run and a project real
-- objects the user owns.

CREATE TABLE IF NOT EXISTS conversations (
    id          {PK},
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    project_id  INTEGER,
    title       TEXT NOT NULL DEFAULT 'New conversation',
    mode        TEXT NOT NULL DEFAULT 'auto',
    message_n   INTEGER NOT NULL DEFAULT 0,
    archived    INTEGER NOT NULL DEFAULT 0,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at DESC);

-- One row per turn. tool_calls holds the streamed tool activity as JSON so a
-- resumed conversation shows the same transcript the live one did.
CREATE TABLE IF NOT EXISTS conversation_messages (
    id              {PK},
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL DEFAULT '',
    tool_calls      TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_cmsg_conv ON conversation_messages(conversation_id, id);

-- A reusable prompt with {named} variables.
CREATE TABLE IF NOT EXISTS saved_prompts (
    id          {PK},
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    org_id      INTEGER,
    name        TEXT NOT NULL,
    template    TEXT NOT NULL,
    shared      INTEGER NOT NULL DEFAULT 0,
    uses        INTEGER NOT NULL DEFAULT 0,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_prompt_user ON saved_prompts(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS projects (
    id          {PK},
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    org_id      INTEGER,
    name        TEXT NOT NULL,
    description TEXT,
    shared      INTEGER NOT NULL DEFAULT 0,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_project_user ON projects(user_id, created_at DESC);

-- Storage accounting. items.data is the artifact, so its byte length is the
-- storage a user consumes. The column is maintained on write rather than
-- computed on read, because summing length() over every row on every page
-- load is exactly the query that gets slow once the product works.
ALTER TABLE items ADD COLUMN bytes INTEGER NOT NULL DEFAULT 0;
ALTER TABLE items ADD COLUMN project_id INTEGER;
ALTER TABLE items ADD COLUMN readonly INTEGER NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS idx_items_project ON items(project_id);
