# Save as: assistant.py

import wikipedia
from datetime import datetime
from dotenv import load_dotenv

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential
)

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool

load_dotenv()

@tool
def calculator(expression: str) -> str:
    """Evaluate mathematical expressions."""

    try:
        import ast
        import operator

        ops = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv
        }

        def eval_expr(node):

            if isinstance(node, ast.Constant):
                return node.value

            elif isinstance(node, ast.BinOp):
                return ops[type(node.op)](
                    eval_expr(node.left),
                    eval_expr(node.right)
                )

        return str(
            eval_expr(
                ast.parse(
                    expression,
                    mode='eval'
                ).body
            )
        )

    except Exception as e:
        return f"Error: {str(e)}"

@tool
def wiki_search(query: str) -> str:
    """Search Wikipedia."""

    try:
        return wikipedia.summary(
            query,
            sentences=3
        )
    except:
        return "Could not find information"

@tool
def get_time() -> str:
    """Get current time."""

    return datetime.now().strftime(
        '%Y-%m-%d %H:%M:%S'
    )

def safety_check(user_input: str):

    dangerous_keywords = [
        'hack',
        'attack',
        'exploit'
    ]

    if any(
        word in user_input.lower()
        for word in dangerous_keywords
    ):
        raise ValueError(
            "Request blocked for safety reasons"
        )

    return user_input

class ConversationalAssistant:

    def __init__(self):

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.7
        )

        self.tools = [
            calculator,
            wiki_search,
            get_time
        ]

        self.chat_history = []

        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=(
                "You are a helpful AI assistant."
            )
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential()
    )
    def chat(self, user_input: str):

        try:

            user_input = safety_check(user_input)

            response = self.agent.invoke({
                "messages": self.chat_history + [
                    {
                        "role": "user",
                        "content": user_input
                    }
                ]
            })

            assistant_response = (
                response["messages"][-1].content
            )

            self.chat_history.append({
                "role": "user",
                "content": user_input
            })

            self.chat_history.append({
                "role": "assistant",
                "content": assistant_response
            })

            if len(self.chat_history) > 10:
                self.chat_history = self.chat_history[-10:]

            return assistant_response

        except Exception as e:

            return f"Error: {str(e)}"

if __name__ == "__main__":

    assistant = ConversationalAssistant()

    print("Assistant ready!")

    while True:

        user_input = input("You: ")

        if user_input.lower() in [
            'quit',
            'exit'
        ]:
            break

        response = assistant.chat(user_input)

        print(f"\nAssistant: {response}\n")