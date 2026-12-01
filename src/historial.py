"""Persistencia local del historial de conversaciones del chatbot.

Cada conversación se guarda como un archivo JSON en ``historial/<id>.json``
con la estructura::

    {
        "id": "20261130-153012-a1b2c3",
        "titulo": "¿Cuánto cuesta la colegiatura?",
        "creado": "2026-11-30T15:30:12",
        "actualizado": "2026-11-30T15:31:40",
        "messages": [{"role": "user", "content": "..."}, ...]
    }
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

LONGITUD_TITULO = 40
_PATRON_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def nuevo_id() -> str:
    """Genera un identificador ordenable por fecha para una conversación nueva."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def _ruta(directorio: Path, chat_id: str) -> Path:
    # Validar el id evita escribir o borrar archivos fuera del directorio.
    if not _PATRON_ID.match(chat_id):
        raise ValueError(f"Identificador de chat inválido: {chat_id!r}")
    return directorio / f"{chat_id}.json"


def generar_titulo(messages: list[dict]) -> str:
    """Usa la primera pregunta del usuario (recortada) como título del chat."""
    for mensaje in messages:
        if mensaje.get("role") == "user":
            texto = " ".join(str(mensaje.get("content", "")).split())
            if len(texto) > LONGITUD_TITULO:
                return texto[: LONGITUD_TITULO - 1].rstrip() + "…"
            return texto or "Conversación"
    return "Conversación nueva"


def guardar_chat(directorio: Path, chat_id: str, messages: list[dict]) -> None:
    """Guarda (o actualiza) una conversación. Las vacías no se guardan."""
    if not messages:
        return
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = _ruta(directorio, chat_id)
    ahora = datetime.now().isoformat(timespec="seconds")
    creado = ahora
    if ruta.exists():
        try:
            creado = json.loads(ruta.read_text(encoding="utf-8")).get("creado", ahora)
        except (OSError, json.JSONDecodeError):
            pass
    datos = {
        "id": chat_id,
        "titulo": generar_titulo(messages),
        "creado": creado,
        "actualizado": ahora,
        "messages": messages,
    }
    temporal = ruta.with_suffix(".json.tmp")
    temporal.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    temporal.replace(ruta)


def cargar_chat(directorio: Path, chat_id: str) -> list[dict]:
    """Devuelve los mensajes de una conversación (lista vacía si no existe o está dañada)."""
    try:
        datos = json.loads(_ruta(directorio, chat_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    mensajes = datos.get("messages", [])
    return mensajes if isinstance(mensajes, list) else []


def listar_chats(directorio: Path) -> list[dict]:
    """Lista {id, titulo, actualizado} de cada chat, del más reciente al más antiguo."""
    if not directorio.exists():
        return []
    chats = []
    for ruta in directorio.glob("*.json"):
        if not _PATRON_ID.match(ruta.stem):
            continue
        try:
            datos = json.loads(ruta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        chats.append(
            {
                "id": ruta.stem,
                "titulo": datos.get("titulo") or "Conversación",
                "actualizado": datos.get("actualizado", ""),
            }
        )
    chats.sort(key=lambda c: c["actualizado"], reverse=True)
    return chats


def eliminar_chat(directorio: Path, chat_id: str) -> None:
    """Borra una conversación del disco si existe."""
    _ruta(directorio, chat_id).unlink(missing_ok=True)
