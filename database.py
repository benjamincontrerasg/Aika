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

# Inicializar la base de datos la primera vez que se importa este módulo
init_db()
