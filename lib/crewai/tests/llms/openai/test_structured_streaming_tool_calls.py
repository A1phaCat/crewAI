import json
from unittest.mock import Mock

from crewai.llms.providers.openai.completion import OpenAICompletion
import httpx
import openai
from pydantic import BaseModel
import pytest


class WeatherResponse(BaseModel):
    summary: str


class WeatherParameters(BaseModel):
    city: str


@pytest.fixture
def transport() -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content)["stream"] is True
        deltas = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_weather",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":'},
                    }
                ],
            },
            {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]},
            {},
        ]
        chunks = [
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "gpt-4o",
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }
            for delta, reason in zip(deltas, [None, None, "tool_calls"], strict=True)
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body + "data: [DONE]\n\n",
        )

    return httpx.MockTransport(respond)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("execute_tool", [False, True])
async def test_structured_stream_preserves_tool_calls(
    transport: httpx.MockTransport, async_call: bool, execute_tool: bool
) -> None:
    llm = OpenAICompletion(model="gpt-4o", api_key="sk-test", stream=True)
    get_weather = Mock(return_value="Sunny")
    tools = [openai.pydantic_function_tool(WeatherParameters, name="get_weather")]
    functions = {"get_weather": get_weather} if execute_tool else None

    if async_call:
        async with openai.AsyncOpenAI(
            api_key="sk-test", http_client=httpx.AsyncClient(transport=transport)
        ) as client:
            llm._async_client = client
            result = await llm.acall(
                "What is the weather in Paris?",
                tools=tools,
                available_functions=functions,
                response_model=WeatherResponse,
            )
    else:
        with openai.OpenAI(
            api_key="sk-test", http_client=httpx.Client(transport=transport)
        ) as client:
            llm._client = client
            result = llm.call(
                "What is the weather in Paris?",
                tools=tools,
                available_functions=functions,
                response_model=WeatherResponse,
            )

    if execute_tool:
        get_weather.assert_called_once_with(city="Paris")
        assert result == "Sunny"
    else:
        get_weather.assert_not_called()
        assert result == [
            {
                "id": "call_weather",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                "index": 0,
            }
        ]
