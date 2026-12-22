-- Phase 9: Academy progress, test attempts and certificates.
--
-- Course content itself lives on disk under content/academy/, version
-- controlled and reviewable. Only a user's progress through it is stored here.

CREATE TABLE IF NOT EXISTS academy_progress (
    id          {PK},
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    course      TEXT NOT NULL,
    unit        TEXT NOT NULL,
    completed   INTEGER NOT NULL DEFAULT 0,
    best_score  REAL NOT NULL DEFAULT 0,
    attempts    INTEGER NOT NULL DEFAULT 0,
    updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
-- One row per user per unit. The unique index is what makes "record an
-- attempt" idempotent instead of growing a row every time somebody retakes a
-- test, which the brief explicitly allows them to do.
CREATE UNIQUE INDEX IF NOT EXISTS idx_progress_unique
    ON academy_progress(user_id, course, unit);
CREATE INDEX IF NOT EXISTS idx_progress_user ON academy_progress(user_id, course);

-- Certificates are issued on passing a course's mastery test. The code is
-- what a public verification page looks up, so it must be unguessable: a
-- certificate anyone can mint by counting upwards is worth nothing.
CREATE TABLE IF NOT EXISTS academy_certificates (
    id          {PK},
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    course      TEXT NOT NULL,
    code        TEXT NOT NULL,
    score       REAL NOT NULL,
    issued_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_cert_code ON academy_certificates(code);
CREATE INDEX IF NOT EXISTS idx_cert_user ON academy_certificates(user_id);
