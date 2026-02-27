from dataclasses import dataclass
from typing import Iterable, List

from sqlalchemy import bindparam, event, text
from sqlalchemy.engine import Engine
from sqlalchemy import create_engine
from pgvector.psycopg import register_vector
from pgvector.sqlalchemy import Vector

from .config import CONFIG


@dataclass(frozen=True)
class DocumentRow:
    id: str
    text: str
    score: float


def get_engine() -> Engine:
    engine = create_engine(CONFIG.database_url, pool_pre_ping=True)

    @event.listens_for(engine, "connect")
    def _register_vector(dbapi_connection, _):
        register_vector(dbapi_connection)

    return engine


def search_documents(engine: Engine, embedding: List[float], limit: int = 5) -> Iterable[DocumentRow]:
    query = text(
        "SELECT id, text, 1 - (embedding <=> :embedding) AS score "
        "FROM documents ORDER BY embedding <=> :embedding LIMIT :limit"
    ).bindparams(bindparam("embedding", type_=Vector(1024)))
    with engine.connect() as conn:
        rows = conn.execute(query, {"embedding": embedding, "limit": limit}).fetchall()
    return [DocumentRow(id=row[0], text=row[1], score=float(row[2])) for row in rows]
