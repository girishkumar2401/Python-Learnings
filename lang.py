# ============================================================
# Step 1: Define tools and model
# ============================================================

import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_mistralai import ChatMistralAI

load_dotenv()


# Create Mistral model
model = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0,
    api_key=os.getenv("MISTRAL_KEY")
)


# ============================================================
# Define tools
# ============================================================

@tool
def multiply(a: int, b: int) -> int:
    """Multiply a and b.

    Args:
        a: First int
        b: Second int
    """
    return a * b





@tool
def divide(a: int, b: int) -> float:
    """Divide a by b.

    Args:
        a: First int
        b: Second int
    """
    return a / b


# ============================================================
# Augment the LLM with tools
# ============================================================

tools = [add, multiply, divide]

tools_by_name = {
    tool.name: tool
    for tool in tools
}

model_with_tools = model.bind_tools(tools)


# ============================================================
# Step 2: Define State
# ============================================================

from langchain.messages import AnyMessage
from typing_extensions import TypedDict, Annotated
import operator


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int


# ============================================================
# Step 3: Define Model Node
# ============================================================

from langchain.messages import SystemMessage


def llm_call(state: MessagesState):
    """
    LLM decides whether to call a tool or answer directly.
    """

    response = model_with_tools.invoke(
        [
            SystemMessage(
                content=(
                    "You are a helpful assistant tasked with "
                    "performing arithmetic on a set of inputs."
                )
            )
        ]
        + state["messages"]
    )

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }


# ============================================================
# Step 4: Define Tool Node
# ============================================================

from langchain.messages import ToolMessage


def tool_node(state: MessagesState):
    """
    Executes the tool calls requested by the LLM.
    """

    result = []

    for tool_call in state["messages"][-1].tool_calls:

        tool = tools_by_name[tool_call["name"]]

        observation = tool.invoke(tool_call["args"])

        result.append(
            ToolMessage(
                content=str(observation),
                tool_call_id=tool_call["id"]
            )
        )

    return {
        "messages": result
    }


# ============================================================
# Step 5: Decide whether to continue or stop
# ============================================================

from typing import Literal
from langgraph.graph import StateGraph, START, END


def should_continue(
    state: MessagesState
) -> Literal["tool_node", END]:

    """
    Decide whether to execute a tool or finish.
    """

    last_message = state["messages"][-1]

    # Mistral requested a tool
    if last_message.tool_calls:
        return "tool_node"

    # No tool call -> finish
    return END


# ============================================================
# Step 6: Build Agent
# ============================================================

# Create graph
agent_builder = StateGraph(MessagesState)


# Add nodes
agent_builder.add_node(
    "llm_call",
    llm_call
)

agent_builder.add_node(
    "tool_node",
    tool_node
)


# ============================================================
# Add edges
# ============================================================

# START -> LLM
agent_builder.add_edge(
    START,
    "llm_call"
)


# LLM -> TOOL or END
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)


# TOOL -> LLM
agent_builder.add_edge(
    "tool_node",
    "llm_call"
)


# ============================================================
# Compile Agent
# ============================================================

agent = agent_builder.compile()


# ============================================================
# Step 7: Run Agent
# ============================================================

from langchain.messages import HumanMessage


messages = [
    HumanMessage(
        content="Multiply 25 and 4."
    )
]


result = agent.invoke(
    {
        "messages": messages,
        "llm_calls": 0
    }
)


# ============================================================
# Step 8: Print Messages
# ============================================================

print("\n========== AGENT EXECUTION ==========\n")

for message in result["messages"]:
    message.pretty_print()


# ============================================================
# Step 9: Generate Graph
# ============================================================

png_data = agent.get_graph(
    xray=True
).draw_mermaid_png()


with open("agent_graph.png", "wb") as f:
    f.write(png_data)


print("\nGraph saved as agent_graph.png")