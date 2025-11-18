from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import asyncio
import os

load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
if not os.environ["GROQ_API_KEY"]:
    raise ValueError("GROQ_API_KEY not set in .env")

async def main():
    client = MultiServerMCPClient({
        "math": {
            "command": "python",
            "args": ["mathserver.py"],
            "transport": "stdio",
        },
        "weather": {
            "url": "http://localhost:8000/mcp",
            "transport": "streamable_http",
        },
    })

    try:
        tools = await client.get_tools()
        print("Loaded tools:", [tool.name for tool in tools])
    except Exception as e:
        print("Could not load all tools:", e)
        tools = []

    # Use a valid model ID
    model = ChatGroq(model="qwen/qwen3-32b")

    agent = create_agent(model, tools)

    try:
        math_response = await agent.ainvoke({
            "messages": [{"role": "user", "content": "what's (3 + 5) x 12?"}]
        })
        print("Math response:", math_response['messages'][-1].content)
    except Exception as e:
        print("Math query failed:", e)

    try:
        weather_response = await agent.ainvoke({
            "messages": [{"role": "user", "content": "what is the weather in California?"}]
        })
        print("Weather response:", weather_response['messages'][-1].content)
    except Exception as e:
        print("Weather query failed:", e)

if __name__ == "__main__":
    asyncio.run(main())
