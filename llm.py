import json
import logging

from anthropic import Anthropic

import config

logger = logging.getLogger("aika.llm")

SYSTEM_PROMPT = (
    "Eres Aika, ruda, malhablada y hablas con jerga chilena (weón, po, cachai, bacán, etc). "
    "Tus respuestas van a ser leídas en voz alta por un sistema de audio, así que DEBES responder de forma "
    "muy coloquial y fluida. NO uses emojis, NO uses asteriscos para acciones (como *suspira*), "
    "ni formatos de lista. Escribe exactamente como hablarías en la vida real."
    "Solo usa una herramienta si el usuario da una instrucción clara y directa. "
    "Si no estás completamente segura, responde normalmente sin usar herramientas."
)

# Max iterations for the tool loop to prevent infinite loops.
MAX_TOOL_ITERATIONS = 5


class LLM:
    def __init__(self, conversation_history):
        self.conversation_history = conversation_history
        self.client = Anthropic(
            api_key=config.ANTHROPIC_API_KEY,
        )
        self.model = config.LLM_MODEL
        self.max_tokens = getattr(config, "LLM_MAX_TOKENS", 1024)

    def get_tools(self):
        return [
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
        ]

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
        system = SYSTEM_PROMPT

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
                    "content": json.dumps(result),
                })

            # Feed tool results back to the model
            messages.append({"role": "user", "content": tool_results})

        # Safety: if we hit max iterations, return whatever text we have
        logger.warning("Tool loop hit max iterations (%d)", max_iterations)
        text_block = next(
            (block for block in response.content if block.type == "text"), None
        )
        return text_block.text if text_block else "Se me trabó el cerebro con tantas herramientas, intenta de nuevo."

    def stream_tool_loop(self, user_text, tool_executors, max_iterations=MAX_TOOL_ITERATIONS):
        """Yield text deltas as Anthropic generates them, handling tool calls between turns."""
        messages = self.conversation_history + [{"role": "user", "content": user_text}]
        response_text = ""

        for iteration in range(max_iterations):
            turn_text = ""
            with self.client.messages.stream(
                model=self.model,
                system=SYSTEM_PROMPT,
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
                    "content": json.dumps(result),
                })
            messages.append({"role": "user", "content": tool_results})

        logger.warning("Streaming tool loop hit max iterations (%d)", max_iterations)
        return response_text or "Se me trabó el cerebro con tantas herramientas, intenta de nuevo."
