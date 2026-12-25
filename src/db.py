import os
import psycopg
from psycopg.types.json import Jsonb

URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:5432/postgres")

def init():
    with psycopg.connect(URL) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS decisions (
            id SERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ DEFAULT now(),
            payment JSONB NOT NULL,
            probability REAL NOT NULL,
            action TEXT NOT NULL)""")

def save(payment, probability, action):
    with psycopg.connect(URL) as conn:
        conn.execute("INSERT INTO decisions (payment, probability, action) VALUES (%s, %s, %s)",
                     (Jsonb(payment), probability, action))
