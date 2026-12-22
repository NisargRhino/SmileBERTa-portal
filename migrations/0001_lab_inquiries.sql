-- Lab inquiries from the "for labs" form on /about.
--
-- A lead capture. The brief calls this out as mattering more than it looks,
-- so it is a table rather than an email that can be lost in a spam folder:
-- the email is a notification, the row is the record.
--
-- handled/notes exist so a follow-up can be tracked without a second system.

CREATE TABLE IF NOT EXISTS lab_inquiries (
    id          {PK},
    name        TEXT NOT NULL,
    email       TEXT NOT NULL,
    institution TEXT,
    group_size  TEXT,
    message     TEXT,
    source      TEXT,
    handled     INTEGER NOT NULL DEFAULT 0,
    notes       TEXT,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_lab_inquiries_created ON lab_inquiries(created_at);
CREATE INDEX IF NOT EXISTS idx_lab_inquiries_handled ON lab_inquiries(handled, created_at);
