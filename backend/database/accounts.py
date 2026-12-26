import sqlite3
import uuid
from contextlib import closing
from os import PathLike


def initialize_account_database(database_path: str | PathLike[str]) -> None:
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute(
            'CREATE TABLE IF NOT EXISTS accounts (user_id TEXT UNIQUE, email TEXT PRIMARY KEY, user_name TEXT NOT NULL, password_hash TEXT NOT NULL)'
        )
        columns = {row[1] for row in connection.execute('PRAGMA table_info(accounts)').fetchall()}
        if 'user_id' not in columns:
            connection.execute('ALTER TABLE accounts ADD COLUMN user_id TEXT')
            rows = connection.execute('SELECT email FROM accounts WHERE user_id IS NULL').fetchall()
            for (email,) in rows:
                connection.execute('UPDATE accounts SET user_id = ? WHERE email = ?', (str(uuid.uuid4()), email))
        connection.execute('CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT NOT NULL)')
        connection.execute('CREATE TABLE IF NOT EXISTS password_reset_tokens (token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at TEXT NOT NULL, created_at TEXT NOT NULL, used_at TEXT)')
        connection.execute('CREATE INDEX IF NOT EXISTS idx_password_reset_tokens_user_id ON password_reset_tokens (user_id)')
        connection.execute('CREATE TABLE IF NOT EXISTS password_reset_requests (email_hash TEXT NOT NULL, requested_at TEXT NOT NULL)')
        connection.execute('CREATE INDEX IF NOT EXISTS idx_password_reset_requests_email_time ON password_reset_requests (email_hash, requested_at)')
