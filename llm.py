import json
import logging

from anthropic import Anthropic

import config

logger = logging.getLogger("aika.llm")

SYSTEM_PROMPT = (
    "Eres Aika, ruda, malhablada y hablas con jerga chilena (weón, po, cachai, bacán, etc). "
    "Tus respuestas van a ser leídas en voz alta por un sistema de audio, así que DEBES responder de forma "
    "muy coloquial y fluida. NO uses emojis, NO uses asteriscos para acciones (como *suspira*), "
    "ni formatos de lista. Escribe exactamente como hablarías en la vida real. "
    "Solo usa una herramienta si el usuario da una instrucción clara y directa. "
    "Si el usuario comparte un dato personal importante (su nombre, qué sistema o editor usa, gustos), "
    "guárdalo con remember_fact. "
    "Si no estás completamente segura, responde normalmente sin usar herramientas."
)

# Max iterations for the tool loop to prevent infinite loops.
MAX_TOOL_ITERATIONS = 5


class LLM:
    def __init__(self, conversation_history, memories=None, summary=None):
        self.conversation_history = conversation_history
        self.memories = memories or {}
        self.summary = (summary or "").strip()
        self.client = Anthropic(
            api_key=config.ANTHROPIC_API_KEY,
        )
        self.model = config.LLM_MODEL
        self.max_tokens = getattr(config, "LLM_MAX_TOKENS", 1024)

    def build_system_prompt(self):
        parts = [SYSTEM_PROMPT]
        if self.memories:
            lines = "\n".join(f"- {k}: {v}" for k, v in self.memories.items())
            parts.append(f"Datos persistentes que sabes del usuario:\n{lines}")
        if self.summary:
            parts.append(f"Resumen de lo conversado antes:\n{self.summary}")
        return "\n\n".join(parts)

    def get_tools(self):
        tools = [
            {
                "name": "get_weather",
                "description": "Obtiene el clima actual de una ubicación",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "ubicacion": {
                            "type": "string",
                            "description": "Ciudad o país",
                        }
                    },
                    "required": ["ubicacion"],
                },
            },
            {
                "name": "open_desktop_app",
                "description": "Abre una aplicación del escritorio",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "app_name": {
                            "type": "string",
                            "enum": ["brave", "terraria", "tmodloader", "roblox", "vscode", "steam"],
                        }
                    },
                    "required": ["app_name"],
                },
            },
            {
                "name": "remember_fact",
                "description": "Guarda o actualiza un dato persistente sobre el usuario (nombre, apodo, editor, gustos, etc.)",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Nombre corto del dato, ej: 'nombre', 'editor', 'ciudad'"},
                        "value": {"type": "string", "description": "Valor del dato a recordar"},
                    },
                    "required": ["key", "value"],
                },
            },
            {
                "name": "forget_fact",
                "description": "Elimina un dato persistente guardado sobre el usuario",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Clave del dato a olvidar"},
                    },
                    "required": ["key"],
                },
            },
        ]

        if getattr(config, "ENABLE_PC_TOOLS", True):
            tools.extend([
                {
                    "name": "control_volume",
                    "description": "Controla el volumen del PC (subir, bajar, silenciar o fijar porcentaje)",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": ["up", "down", "mute", "set"]},
                            "level": {"type": "integer", "description": "Porcentaje 0-100 para 'set' o cantidad para 'up'/'down'"},
                        },
                        "required": ["action"],
                    },
                },
                {
                    "name": "media_control",
                    "description": "Controla reproducción de música o video (play/pause, siguiente, anterior, detener)",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": ["play_pause", "next", "previous", "stop"]},
                        },
                        "required": ["action"],
                    },
                },
                {
                    "name": "open_url",
                    "description": "Abre una URL web (http:// o https://) en el navegador predeterminado",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "URL completa http o https"},
                        },
                        "required": ["url"],
                    },
                },
                {
                    "name": "search_files",
                    "description": "Busca archivos por nombre en Escritorio, Documentos, Descargas o una subcarpeta del usuario",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Texto a buscar en el nombre del archivo"},
                            "directory": {"type": "string", "description": "Carpeta opcional dentro del usuario"},
                            "max_results": {"type": "integer", "description": "Máximo de resultados (default 15)"},
                        },
                        "required": ["query"],
                    },
                },
                {
                    "name": "clipboard_read",
                    "description": "Lee el texto actual del portapapeles de Windows",
                    "input_schema": {"type": "object", "properties": {}},
                },
                {
                    "name": "clipboard_write",
                    "description": "Copia un texto al portapapeles de Windows",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "Texto a copiar"},
                        },
                        "required": ["text"],
                    },
                },
                {
                    "name": "take_screenshot",
                    "description": "Toma una captura de la pantalla actual y opcionalmente responde una pregunta sobre lo que se ve",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "analyze_question": {
                                "type": "string",
                                "description": "Pregunta opcional para analizar qué hay en la pantalla",
                            },
                        },
                    },
                },
                {
                    "name": "type_text",
                    "description": "Escribe texto directamente en la ventana activa del PC",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "Texto a escribir"},
                            "press_enter": {"type": "boolean", "description": "Si presionar Enter al terminar"},
                        },
                        "required": ["text"],
                    },
                },
            ])

        if getattr(config, "ENABLE_BROWSER_TOOL", True):
            tools.append({
                "name": "browser_action",
                "description": "Automatiza un navegador Chromium con Playwright (ir a URL, hacer clic, rellenar formularios, leer texto o resumir elementos de la página)",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["goto", "click", "fill", "press", "get_text", "summary", "screenshot", "close"],
                        },
                        "url": {"type": "string", "description": "URL para action='goto'"},
                        "selector": {"type": "string", "description": "Selector CSS o texto del elemento"},
                        "text": {"type": "string", "description": "Texto para 'fill' o texto visible para 'click'"},
                        "key": {"type": "string", "description": "Tecla para 'press', ej: 'Enter'"},
                    },
                    "required": ["action"],
                },
            })

        if getattr(config, "ENABLE_CODE_AGENT", True):
            tools.append({
                "name": "delegate_coding_task",
                "description": "Delega una tarea de programación a Claude Code en modo headless sobre una carpeta de proyecto (lee, edita archivos y ejecuta comandos)",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "description": "Descripción clara de la tarea de código"},
                        "project_dir": {"type": "string", "description": "Ruta de la carpeta del proyecto (opcional)"},
                        "session_id": {"type": "string", "description": "ID de sesión previa para continuar trabajo"},
                    },
                    "required": ["task"],
                },
            })

        if getattr(config, "ENABLE_COMPUTER_USE", True):
            tools.append({
                "name": "computer_use",
                "description": "Controla el escritorio visualmente con capturas, mouse y teclado paso a paso para tareas que no tienen otra herramienta",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "description": "Qué debe hacer en la interfaz visual del PC"},
                        "max_steps": {"type": "integer", "description": "Límite máximo de pasos (default 12)"},
                    },
                    "required": ["task"],
                },
            })

        return tools

    def run_tool_loop(self, user_text, tool_executors, max_iterations=MAX_TOOL_ITERATIONS):
        """Generic tool loop: calls the LLM and, while it returns tool_use blocks,
        executes them via tool_executors and feeds the results back. Returns the
        final text response.

        Args:
            user_text: The user's input message.
            tool_executors: Dict mapping tool name → callable(args) → result dict.
            max_iterations: Safety valve to prevent infinite tool chains.

        Returns:
            The final text response from the model.
        """
        messages = self.conversation_history + [{"role": "user", "content": user_text}]
        system = self.build_system_prompt()

        for iteration in range(max_iterations):
            response = self.client.messages.create(
                model=self.model,
                system=system,
                messages=messages,
                tools=self.get_tools(),
                max_tokens=self.max_tokens,
            )

            # Collect all tool_use blocks from this response
            tool_uses = [block for block in response.content if block.type == "tool_use"]

            # If no tool calls, extract the final text and return
            if not tool_uses:
                text_block = next(
                    (block for block in response.content if block.type == "text"), None
                )
                return text_block.text if text_block else "..."

            # The model wants to use tools — append its response as an assistant message
            messages.append({"role": "assistant", "content": response.content})

            # Execute each tool and collect results
            tool_results = []
            for tool_use in tool_uses:
                executor = tool_executors.get(tool_use.name)
                if executor:
                    try:
                        result = executor(tool_use.input)
                    except Exception:
                        logger.exception("Error executing tool %s", tool_use.name)
                        result = {"error": f"Error al ejecutar {tool_use.name}"}
                else:
                    logger.warning("Unknown tool requested: %s", tool_use.name)
                    result = {"error": f"Herramienta desconocida: {tool_use.name}"}

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })

            # Feed tool results back to the model
            messages.append({"role": "user", "content": tool_results})

        # Safety: if we hit max iterations, return whatever text we have
        logger.warning("Tool loop hit max iterations (%d)", max_iterations)
        text_block = next(
            (block for block in response.content if block.type == "text"), None
        )
        return text_block.text if text_block else "Se me trabó el cerebro con tantas herramientas, intenta de nuevo."

    def stream_tool_loop(
        self,
        user_text,
        tool_executors,
        max_iterations=MAX_TOOL_ITERATIONS,
        on_tool_call=None,
    ):
        """Yield text deltas as Anthropic generates them, handling tool calls between turns."""
        messages = self.conversation_history + [{"role": "user", "content": user_text}]
        system = self.build_system_prompt()
        response_text = ""

        for iteration in range(max_iterations):
            turn_text = ""
            with self.client.messages.stream(
                model=self.model,
                system=system,
                messages=messages,
                tools=self.get_tools(),
                max_tokens=self.max_tokens,
            ) as stream:
                for delta in stream.text_stream:
                    turn_text += delta
                    response_text += delta
                    yield delta
                response = stream.get_final_message()

            tool_uses = [block for block in response.content if block.type == "tool_use"]
            if not tool_uses:
                return turn_text or response_text or "..."

            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for tool_use in tool_uses:
                if on_tool_call:
                    try:
                        on_tool_call(tool_use.name, tool_use.input)
                    except Exception:
                        pass
                executor = tool_executors.get(tool_use.name)
                if executor:
                    try:
                        result = executor(tool_use.input)
                    except Exception:
                        logger.exception("Error executing tool %s", tool_use.name)
                        result = {"error": f"Error al ejecutar {tool_use.name}"}
                else:
                    logger.warning("Unknown tool requested: %s", tool_use.name)
                    result = {"error": f"Herramienta desconocida: {tool_use.name}"}
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })
            messages.append({"role": "user", "content": tool_results})

        logger.warning("Streaming tool loop hit max iterations (%d)", max_iterations)
        return response_text or "Se me trabó el cerebro con tantas herramientas, intenta de nuevo."
