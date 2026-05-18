import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import ToolMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="Weather Forecast LLM System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variable cache as requested.
# Structure: {"lahore": {"city": "Lahore", "fetched_at": "...", "source": "rapidapi", "data": {...}}}
WEATHER_STATS: Dict[str, Dict[str, Any]] = {}


class ChatRequest(BaseModel):
    message: str = Field(..., description="User weather question")
    city: Optional[str] = Field(..., description="Optional city selected in UI")
    force_refresh: bool = Field(..., description="Fetch latest data even when cached data exists")


class ChatResponse(BaseModel):
    response: Dict[str, Any]


def _json_fallback(content: str) -> Dict[str, Any]:
    """Parse model JSON safely; return valid JSON even if the model slips."""
    try:
        return json.loads(content)
    except Exception:
        return {
            "intent": "unknown",
            "city": None,
            "used_tool": False,
            "data_source": "llm_text_fallback",
            "answer": content,
            "weather": None,
            "recommendations": [],
            "missing_information": ["The model did not return valid JSON."],
            "error": None,
        }


def _normalize_city(city: str) -> str:
    return city.strip().lower()


def call_rapid_weather_api(city: str) -> Dict[str, Any]:
    """Fetch latest weather for a city from RapidAPI.

    The exact URL/path/query parameter can differ in RapidAPI playgrounds, so they are env-configurable.
    """
    rapidapi_key = os.getenv("RAPIDAPI_KEY")
    rapidapi_host = os.getenv("RAPIDAPI_HOST", "weather-api167.p.rapidapi.com")
    weather_api_url = os.getenv("WEATHER_API_URL", "https://weather-api167.p.rapidapi.com/weather")
    city_param = os.getenv("WEATHER_CITY_QUERY_PARAM", "city")

    if not rapidapi_key:
        raise RuntimeError("RAPIDAPI_KEY is missing. Add it to your .env file.")

    headers = {
        "X-RapidAPI-Key": rapidapi_key,
        "X-RapidAPI-Host": rapidapi_host,
    }
    params = {city_param: city}

    response = requests.get(weather_api_url, headers=headers, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


@tool
def get_current_weather(city: str, force_refresh: bool) -> str:
    """Get current weather data for a city. Uses global cache first, then RapidAPI if needed."""
    if not city or not city.strip():
        return json.dumps({"error": "City is required to fetch weather data."})

    key = _normalize_city(city)
    if key in WEATHER_STATS and not force_refresh:
        cached = WEATHER_STATS[key]
        return json.dumps({
            "status": "success",
            "source": "global_cache",
            "city": cached["city"],
            "fetched_at": cached["fetched_at"],
            "data": cached["data"],
        })

    try:
        api_data = call_rapid_weather_api(city)
        WEATHER_STATS[key] = {
            "city": city,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "source": "rapidapi",
            "data": api_data,
        }
        return json.dumps({
            "status": "success",
            "source": "rapidapi",
            "city": city,
            "fetched_at": WEATHER_STATS[key]["fetched_at"],
            "data": api_data,
        })
    except Exception as exc:
        return json.dumps({
            "status": "error",
            "source": "rapidapi",
            "city": city,
            "error": str(exc),
        })


few_shot_examples = [
    {
        "input": "What is humidity?",
        "output": json.dumps({
            "intent": "general_weather_question",
            "city": None,
            "used_tool": False,
            "data_source": "llm_knowledge",
            "answer": "Humidity is the amount of water vapor in the air. High humidity can make hot weather feel warmer because sweat evaporates more slowly.",
            "weather": None,
            "recommendations": [],
            "missing_information": [],
            "error": None,
        }, ensure_ascii=False),
    },
    {
        "input": "Current weather in Lahore?",
        "output": json.dumps({
            "intent": "current_weather",
            "city": "Lahore",
            "used_tool": True,
            "data_source": "global_cache_or_rapidapi",
            "answer": "The latest weather for Lahore is summarized using the available weather data.",
            "weather": {
                "temperature": "value if available",
                "condition": "condition if available",
                "humidity": "value if available",
                "wind": "value if available"
            },
            "recommendations": ["Use the forecast details to decide clothing, travel, and outdoor activity plans."],
            "missing_information": [],
            "error": None,
        }, ensure_ascii=False),
    },
    {
        "input": "Is it raining now?",
        "output": json.dumps({
            "intent": "current_weather",
            "city": None,
            "used_tool": False,
            "data_source": "none",
            "answer": "Please provide a city so I can check the current rain status.",
            "weather": None,
            "recommendations": [],
            "missing_information": ["city"],
            "error": None,
        }, ensure_ascii=False),
    },
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=few_shot_examples,
)

SYSTEM_PROMPT = """
ROLE:
You are WeatherJSON-Agent, a careful weather assistant connected to a weather API tool.

CONTEXT:
The backend keeps weather stats in global variables. For current weather requests, use the get_current_weather tool when a city is available. The tool first checks the global cache and only calls RapidAPI if no cached stats exist or force_refresh is true. The final user-facing response must be generated by you from tool data.

INPUT:
User message: a weather-related question. Optional city may be supplied by the frontend.

PROMPT ENGINEERING / REASONING METHOD:
Classify the user intent internally. Think through the answer step by step privately, but never reveal chain-of-thought. Only provide a concise final JSON object. For current weather questions, extract the city. If the city is missing, do not call the tool; ask for the missing city in JSON.

OUTPUT FORMAT:
Return ONLY valid JSON with these keys:
{
  "intent": "general_weather_question | current_weather | forecast_question | unclear",
  "city": string or null,
  "used_tool": boolean,
  "data_source": "global_cache | rapidapi | global_cache_or_rapidapi | llm_knowledge | none | error",
  "answer": string,
  "weather": object or null,
  "recommendations": array of strings,
  "missing_information": array of strings,
  "error": string or null
}

CONSTRAINTS:
- JSON only. No markdown. No code fences.
- Do not invent live weather data.
- Use the tool for current weather when city is known.
- If the API/tool returns an error, explain it briefly in the error field and keep answer helpful.
- For general educational weather questions, answer directly without tool use.
- Keep answer concise and practical.
"""


def build_messages(user_message: str, city: Optional[str], force_refresh: bool):
    city_context = f"\nFrontend city value: {city}" if city else ""
    refresh_context = f"\nforce_refresh: {force_refresh}"
    prompt_value = ChatPromptTemplate.from_messages([
        SystemMessage(content=SYSTEM_PROMPT),
        few_shot_prompt,
        ("human", "{user_input}"),
    ]).invoke({"user_input": user_message + city_context + refresh_context})
    return prompt_value.to_messages()


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Weather Forecast LLM System backend is running."}


@app.get("/cache")
def get_cache():
    return {"weather_stats": WEATHER_STATS}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not os.getenv("OPENAI_API_KEY"):
        return ChatResponse(response={
            "intent": "unclear",
            "city": request.city,
            "used_tool": False,
            "data_source": "error",
            "answer": "OPENAI_API_KEY is missing. Add it to your .env file.",
            "weather": None,
            "recommendations": [],
            "missing_information": [],
            "error": "OPENAI_API_KEY is missing.",
        })

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    llm_with_tools = llm.bind_tools([get_current_weather], strict=True)

    messages = build_messages(request.message, request.city, request.force_refresh)
    first_response = llm_with_tools.invoke(messages)

    if first_response.tool_calls:
        tool_messages = []
        for tool_call in first_response.tool_calls:
            if tool_call["name"] == "get_current_weather":
                args = dict(tool_call.get("args") or {})
                if request.city and not args.get("city"):
                    args["city"] = request.city
                args["force_refresh"] = request.force_refresh or bool(args.get("force_refresh", False))
                tool_result = get_current_weather.invoke(args)
                tool_messages.append({"tool_call_id": tool_call["id"], "content": tool_result})

        final_messages = messages + [first_response]
        for tm in tool_messages:
            final_messages.append(ToolMessage(content=tm["content"], tool_call_id=tm["tool_call_id"]))
        final_response = llm.invoke(final_messages)
        return ChatResponse(response=_json_fallback(final_response.content))

    return ChatResponse(response=_json_fallback(first_response.content))
