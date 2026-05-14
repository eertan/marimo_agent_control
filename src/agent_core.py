import asyncio
import marimo as mo
from typing import Any, List
from google.genai import types
from google.adk.agents.llm_agent import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.planners import BuiltInPlanner
from google.genai.types import ThinkingConfig

from src.state_manager import registry

# App Constants
APP_NAME = "marimo_dashboard"
USER_ID = "marimo_user"
SESSION_ID = "session_001"

# Define the tools the agent will use
def get_dashboard_status() -> dict:
    """Returns the current state of all dashboard controls and values."""
    return {"status": "success", "report": registry.get_schema()}

def update_dashboard_setting(key: str, value: Any) -> dict:
    """Updates a dashboard element (slider, toggle, etc.) to a new value."""
    try:
        report = registry.set_value(key, value)
        return {"status": "success", "report": report}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}

def get_data_summary() -> dict:
    """Returns a statistical summary of the visible data."""
    data = registry.get_data("main_data")
    if data is None:
        return {"status": "error", "error_message": "No data registered."}
    
    threshold = registry.get_value("threshold")
    filtered = data[data['x'] < threshold]
    report = f"Data Summary (Threshold < {threshold}):\n" + filtered.describe().to_string()
    return {"status": "success", "report": report}

# Global singletons
_agent = None
_runner = None
_session_service = None
_init_lock = asyncio.Lock()

async def ensure_initialized():
    global _agent, _runner, _session_service
    async with _init_lock:
        if _agent is not None:
            return

        thinking_config = ThinkingConfig(include_thoughts=True, thinking_budget=1024)
        planner = BuiltInPlanner(thinking_config=thinking_config)

        _agent = LlmAgent(
            model="gemini-3.1-pro-preview",
            name="DashboardController",
            instruction=(
                "You are a sophisticated dashboard assistant. You control a Marimo-based "
                "interactive app. Always explain your actions to the user."
            ),
            planner=planner,
            tools=[get_dashboard_status, update_dashboard_setting, get_data_summary]
        )

        _session_service = InMemorySessionService()
        await _session_service.create_session(
            app_name=APP_NAME, 
            user_id=USER_ID, 
            session_id=SESSION_ID
        )
        _runner = Runner(agent=_agent, app_name=APP_NAME, session_service=_session_service)

async def run_agent_turn(query: str) -> Any:
    """Runs a turn and returns a Marimo-renderable object with collapsible thoughts."""
    await ensure_initialized()
    
    content = types.Content(role='user', parts=[types.Part(text=query)])
    
    thoughts: List[str] = []
    final_response_parts: List[str] = []
    
    async for event in _runner.run_async(
        user_id=USER_ID, 
        session_id=SESSION_ID, 
        new_message=content
    ):
        # 1. Capture explicit thought events if the runner yields them
        if hasattr(event, 'thought') and event.thought:
            thoughts.append(event.thought)
        
        # 2. Inspect final response for embedded thoughts (common in Gemini 3.1)
        if event.is_final_response() and event.content:
            for part in event.content.parts:
                # Some SDK versions use .thought attribute on the part itself
                if hasattr(part, 'thought') and part.thought:
                    thoughts.append(part.text)
                # Or check if it's a specific 'thought' part type if the SDK allows
                elif getattr(part, 'role', None) == 'thought':
                    thoughts.append(part.text)
                else:
                    final_response_parts.append(part.text)
    
    # Build UI components
    output_parts = []
    
    if thoughts:
        full_thought_text = "".join(thoughts).strip()
        if full_thought_text:
            output_parts.append(
                mo.accordion({"🧠 Agent's Internal Reasoning": mo.md(full_thought_text)})
            )
    
    if final_response_parts:
        output_parts.append(mo.md("".join(final_response_parts).strip()))
    else:
        # Fallback: if we only got thoughts but no final text, display something
        if thoughts:
            output_parts.append(mo.md("*Agent processed the request via the reasoning shown above.*"))
        else:
            output_parts.append(mo.md("*Agent completed task.*"))
        
    return mo.vstack(output_parts)
