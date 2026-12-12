import sqlite3
import os
import config

DB_PATH = os.path.join(config.DATA_DIR, "chat_history.db")


def _connect():
    """Abre una conexión con WAL activado para evitar 'database is locked' con requests concurrentes."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_session ON messages(session_id)')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(session_id, key)
        )
    ''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id)')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS conversation_summaries (
            session_id TEXT PRIMARY KEY,
            summary TEXT NOT NULL DEFAULT '',
            last_message_id INTEGER NOT NULL DEFAULT 0,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def save_message(session_id, role, content):
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO messages (session_id, role, content)
        VALUES (?, ?, ?)
    ''', (session_id, role, content))
    conn.commit()
    conn.close()

def get_history(session_id, limit=config.HISTORY_MAX_MESSAGES):
    """
    Devuelve los últimos N mensajes en el formato que espera el LLM.
    Se ordenan cronológicamente (los más antiguos primero).
    """
    conn = _connect()
    cursor = conn.cursor()
    
    # Obtenemos los últimos N mensajes ordenados descendente, y luego los invertimos.
    cursor.execute('''
        SELECT role, content FROM messages
        WHERE session_id = ?
        ORDER BY id DESC
        LIMIT ?
    ''', (session_id, limit))
    rows = cursor.fetchall()
    conn.close()
    
    # rows viene [(role, content), ...] del más nuevo al más viejo
    history = []
    for row in reversed(rows):
        history.append({
            "role": row[0],
            "content": row[1]
        })
    return history

def get_full_history_for_ui(session_id, offset=0, limit=50):
    """Devuelve el historial paginado para la UI de chat.
    
    Args:
        session_id: ID de sesión del usuario.
        offset: Número de mensajes a saltar desde el inicio.
        limit: Máximo de mensajes a devolver. 0 = sin límite (compatibilidad).
    """
    conn = _connect()
    cursor = conn.cursor()
    if limit > 0:
        cursor.execute('''
            SELECT role, content FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            LIMIT ? OFFSET ?
        ''', (session_id, limit, offset))
    else:
        cursor.execute('''
            SELECT role, content FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
        ''', (session_id,))
    rows = cursor.fetchall()
    conn.close()
    
    history = []
    for row in rows:
        history.append({
            "role": row[0],
            "content": row[1]
        })
    return history

def get_message_count(session_id):
    """Devuelve el total de mensajes de una sesión (para paginación)."""
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute('SELECT COUNT(*) FROM messages WHERE session_id = ?', (session_id,))
    count = cursor.fetchone()[0]
    conn.close()
    return count


def upsert_memory(session_id, key, value):
    """Guarda o actualiza un dato persistente asociado a la sesión."""
    clean_key = (key or "").strip().lower()
    clean_val = (value or "").strip()
    if not clean_key or not clean_val:
        return False
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO memories (session_id, key, value, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(session_id, key) DO UPDATE SET
            value = excluded.value,
            updated_at = CURRENT_TIMESTAMP
    ''', (session_id, clean_key, clean_val))
    conn.commit()
    conn.close()
    return True


def delete_memory(session_id, key):
    """Elimina un dato persistente por clave."""
    clean_key = (key or "").strip().lower()
    if not clean_key:
        return False
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        'DELETE FROM memories WHERE session_id = ? AND key = ?',
        (session_id, clean_key),
    )
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def get_memories(session_id):
    """Devuelve un dict {key: value} con todos los datos persistentes de la sesión."""
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT key, value FROM memories WHERE session_id = ? ORDER BY updated_at ASC, id ASC',
        (session_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return {row[0]: row[1] for row in rows}


def get_summary(session_id):
    """Devuelve {'summary': str, 'last_message_id': int} para la sesión."""
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT summary, last_message_id FROM conversation_summaries WHERE session_id = ?',
        (session_id,),
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return {"summary": "", "last_message_id": 0}
    return {"summary": row[0] or "", "last_message_id": int(row[1] or 0)}


def update_summary(session_id, summary, last_message_id):
    """Guarda o actualiza el resumen rodante de la sesión."""
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO conversation_summaries (session_id, summary, last_message_id, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(session_id) DO UPDATE SET
            summary = excluded.summary,
            last_message_id = excluded.last_message_id,
            updated_at = CURRENT_TIMESTAMP
    ''', (session_id, (summary or "").strip(), int(last_message_id)))
    conn.commit()
    conn.close()


def get_unsummarized_messages(session_id, keep_recent=config.HISTORY_MAX_MESSAGES):
    """Devuelve [(id, role, content), ...] de mensajes anteriores a la ventana reciente
    que todavía no fueron incluidos en el resumen rodante."""
    last_id = get_summary(session_id)["last_message_id"]
    conn = _connect()
    cursor = conn.cursor()
    if keep_recent > 0:
        cursor.execute('''
            SELECT id, role, content FROM messages
            WHERE session_id = ?
              AND id > ?
              AND id NOT IN (
                  SELECT id FROM messages
                  WHERE session_id = ?
                  ORDER BY id DESC
                  LIMIT ?
              )
            ORDER BY id ASC
        ''', (session_id, last_id, session_id, keep_recent))
    else:
        cursor.execute('''
            SELECT id, role, content FROM messages
            WHERE session_id = ? AND id > ?
            ORDER BY id ASC
        ''', (session_id, last_id))
    rows = cursor.fetchall()
    conn.close()
    return rows


# Inicializar la base de datos la primera vez que se importa este módulo
init_db()
