# Database layout

The current SQLite account/session/audit database remains at `backend/accounts.db`. Supabase CLI configuration, migrations, and Edge Functions remain in the root `supabase/` directory to preserve the existing Supabase workflow.

The `sqlite/` and `supabase/` folders here provide the requested database catalog without duplicating live database files or migrations.
