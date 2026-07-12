import os
import yfinance as yf
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from openai import OpenAI
from openai import Agent

load_dotenv()

# ------------------------------
# Structured output model
# ------------------------------


class QueryAnalysisOutput(BaseModel):
    symbols: list[str] = Field(..., description="List of stock ticker symbols")
    timeframe: str = Field(..., description="Time period eg : 1d, 1m, 1y")
    action: str = Field(..., description="Action needed e.g fetch, plot")


# ------------------------------
# OpenAI Client (pointing to Ollama)
# ------------------------------
client = OpenAI(
    base_url="http://localhost:11434/v1",  # Ollama’s OpenAI-compatible endpoint
    api_key="not-needed"  # Ollama ignores this
)

# ------------------------------
# Define Agents
# ------------------------------
query_parser_agent = Agent(
    client=client,
    name="Stock Data Analyst",
    instructions="""You are a financial analyst. 
    Analyse the user query and extract stock details.
    Respond ONLY in valid JSON that matches this schema:
    {
        "symbols": ["TSLA", "AAPL"],
        "timeframe": "1y",
        "action": "plot"
    }"""
)

code_writing_agent = Agent(
    client=client,
    name="Expert Senior Python Developer",
    instructions="""You are an expert python developer. 
    Write production-ready Python code to fetch and visualize stock market data. 
    Always return full runnable code."""
)

code_executing_agent = Agent(
    client=client,
    name="Code Execution Expert",
    instructions="""You review and execute Python code from the developer. 
    If errors occur, fix them or delegate back to the developer."""
)

# ------------------------------
# Orchestration (manual Crew replacement)
# ------------------------------


def run_financial_analysis(query: str):
    # Step 1: Parse query
    parse_resp = query_parser_agent.run(
        messages=[{"role": "user", "content": query}])
    print("\n[Query Parser Output]", parse_resp.output_text)
    parsed = QueryAnalysisOutput.model_validate_json(parse_resp.output_text)

    # Step 2: Ask code-writing agent to generate Python code
    code_prompt = f"""
    Write a Python script to {parsed.action} stock data 
    for symbols {parsed.symbols} over timeframe {parsed.timeframe}.
    """
    code_resp = code_writing_agent.run(
        messages=[{"role": "user", "content": code_prompt}])
    print("\n[Generated Code]", code_resp.output_text)

    # Step 3: Send to execution agent
    exec_prompt = f"Here is the code to execute:\n{code_resp.output_text}"
    exec_resp = code_executing_agent.run(
        messages=[{"role": "user", "content": exec_prompt}])
    print("\n[Execution Result]", exec_resp.output_text)

    return exec_resp.output_text


# ------------------------------
# Entry Point
# ------------------------------
if __name__ == "__main__":
    query = input("Enter the stock to analyze: ")
    result = run_financial_analysis(query)
    print("\nFinal Result:", result)
