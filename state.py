from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    # this will hold all the information - a shared memory for our multi-agent system
    # we want to maintain conversation history 
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # for the routing logic, supervisors updates this field
    next: str