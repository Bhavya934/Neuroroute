# Acme Cloud: Security and Data Handling

## Encryption

All customer data is encrypted at rest with AES-256 and in transit with TLS 1.3. Encryption
keys are rotated every 90 days. Enterprise customers may supply and manage their own keys.

## Data regions

Customers choose one of four regions when creating a project: Mumbai, Frankfurt, Virginia or
Singapore. Data never leaves the chosen region unless the customer enables cross-region
backups. A project's region cannot be changed after creation; moving requires creating a new
project and migrating the data.

## Backups

The Starter plan has no automatic backups. The Pro plan takes a backup every day and keeps
it for 14 days. The Enterprise plan takes a backup every 6 hours and keeps it for 90 days.
Restoring a backup takes about 10 minutes per 50 GB of data.

## Access control

Accounts support three roles. An Owner can manage billing, members and all projects. An
Editor can deploy and change projects but cannot see billing. A Viewer has read-only access.
Two-factor authentication is optional on Starter and Pro and mandatory for every member of
an Enterprise account.

## Audit logs

Every login, deployment, permission change and API key creation is written to an audit log.
Logs are kept for 30 days on Pro and for 1 year on Enterprise. The Starter plan has no audit
log.

## Data deletion

When a customer deletes a project, the data is removed from live systems within 24 hours and
from all backups within 35 days. When an account is closed, all data is deleted within 60
days.

## Reporting a vulnerability

Security researchers can report vulnerabilities to the security team. Reports are
acknowledged within 2 business days. Critical issues are fixed within 7 days and all other
issues within 30 days.
