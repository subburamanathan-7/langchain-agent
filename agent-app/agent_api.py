import os
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from pydantic import BaseModel

from langchain_community.chat_models import ChatOllama
from langchain.agents import Tool, initialize_agent
from langchain.agents.agent_types import AgentType
from langchain_experimental.tools import PythonREPLTool
from langchain.memory import ConversationBufferMemory
import math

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



llm = ChatOllama(model="llama3")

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

memory  = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True
)

app = FastAPI()

class Query(BaseModel):
    query : str

@app.post("/agent")
async def run_agent(request : Query):
    result = agent.run(request)
    return {"response": result}