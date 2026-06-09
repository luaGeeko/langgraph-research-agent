"""This module defines our three nodes --> Researcher node, Reviewer node and the Supervisor node """
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage
from state import AgentState
from tools import agent_tools

# load the env details fron .env file for connection
load_dotenv()

llm_chat_model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"), temperature=0.2)
# bind our tools to the gemini
llm_with_agent_tools = llm_chat_model.bind_tools(agent_tools)

def researcher_node(state: AgentState) -> dict:
    """
    The Researcher Agent. It looks at the conversation history,
    decides which tool to use, fetches data, and appends the result.
    """
    messages = state["messages"]
    
    #  prompt forcing the agent to focus strictly on technical extraction
    system_instruction = (
        "You are an expert Research Assistant. Your sole job is to find relevant academic literature "
        "and technical context using your available tools (ArXiv and DuckDuckGo). "
        "Extract concrete mathematical concepts, methodologies, and findings. "
        "Be concise and factual. Do not synthesize a final review; just output your raw extracted findings."
    )
    
    # injects our system instruction into the conversation context
    full_messages = [{"role": "system", "content": system_instruction}] + messages
    
    # connects with gemini for repsons4e
    response = llm_with_agent_tools.invoke(full_messages)
    
    # return the update to our state dictionary
    return {"messages": [response]}