-- Finish the organisation invite table (Phase 4.2 "seats", Phase 9.6).
--
-- 0004 created org_invites with id, org_id, email, token, invited_by,
-- accepted_at and created_at, and described exactly the flow this completes.
-- Nothing ever wrote to it: there was no way to create an organisation or
-- invite anyone, so "10 seats" on the Lab tier was a promise nothing could
-- keep and `seats` sat in pricing.UNBUILT.
--
-- Two columns were missing to make the flow work rather than merely record
-- that something happened.
--
-- accepted_by: accepted_at says an invite was used but not by whom. Without
-- the user id there is no way to show an owner who took which seat, and no
-- way to tell a reused link from a fresh one when the row is read back.
--
-- revoked_at: an owner who invites the wrong address had no way to take the
-- seat back. Deleting the row would work and is wrong, for the same reason
-- removing a member does not delete their work: the offer happened, and a
-- withdrawn invite is a thing to show, not a thing to erase. It also keeps
-- the link dead rather than merely absent, so an old link cannot be
-- reinstated by a later invite reusing a token.
--
-- The token column keeps its name. It is the capability to join: whoever
-- holds it can take a seat until the invite is accepted or revoked, so it is
-- generated with secrets.token_urlsafe and is never derived from the email
-- or the organisation id.

ALTER TABLE org_invites ADD COLUMN accepted_by INTEGER;
ALTER TABLE org_invites ADD COLUMN revoked_at TIMESTAMP;
