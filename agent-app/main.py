import os
from dotenv import load_dotenv

from langchain_ollama import ChatOllama

# Tools
from langchain.agents import Tool
from langchain_experimental.tools import PythonREPLTool
import math

# Agent
from langchain.agents import initialize_agent
from langchain.agents.agent_types import AgentType

# Memory
from langchain.memory import ConversationBufferMemory

load_dotenv()

def calculator(expression):
    """Evaluate mathematical expressions safely"""
    try:
        # Replace common math functions and symbols
        expression = expression.replace('^', '**')
        expression = expression.replace('sqrt', 'math.sqrt')
        expression = expression.replace('sin', 'math.sin')
        expression = expression.replace('cos', 'math.cos')
        expression = expression.replace('tan', 'math.tan')
        expression = expression.replace('log', 'math.log')
        expression = expression.replace('ln', 'math.log')
        expression = expression.replace('pi', 'math.pi')
        expression = expression.replace('e', 'math.e')
        
        # Evaluate the expression
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"


llm = ChatOllama(
    model = "llama3.2",
    temperature=0
)

tools = [
    Tool.from_function(
        func = calculator,
        name = "Calculator",
        description = "Evaluates mathematical expressions. Supports basic operations (+, -, *, /, **), math functions (sqrt, sin, cos, tan, log), and constants (pi, e). Use ^ for exponentiation."
    ),
    Tool.from_function(
        func = PythonREPLTool().run,
        name = "PythonREPL",
        description = "Executes Valid Python Code"
    )
]


memory = ConversationBufferMemory(memory_keys="chat_history", return_messages=True)

agent = initialize_agent(
    tools = tools,
    llm = llm,
    agent = AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    memory=memory,
    verbose=True,
    max_iterations=1  # Limit iterations to prevent infinite loops
)


if __name__ == "__main__":
    print("Welcome! Ask me anything (type 'exit' to quit).\n")

    while True:
        query = input("You: ")
        if query.lower() in ["exit", "quit"]:
            break
        response = agent.run(query)
        print("Agent:", response)

    
    for msg in memory.chat_memory.messages:
        print(f"{msg.type.upper()}: {msg.content}")




