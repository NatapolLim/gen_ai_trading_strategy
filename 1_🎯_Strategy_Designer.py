import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage
import io
import sys
from contextlib import redirect_stderr, redirect_stdout
import traceback
import os
import tempfile
import base64
import matplotlib.pyplot as plt
import matplotlib
import json
import glob
import re
from datetime import datetime
import logging
from datetime import datetime
from pathlib import Path

matplotlib.use("Agg")  # Use non-interactive backend

from dotenv import load_dotenv

load_dotenv()

# Setup simple logging for LLM usage
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("llm_usage.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# OpenAI GPT-4 pricing (approximate rates as of 2024)
LLM_PRICING = {
    "gpt-4": {"input": 3 / 1e6, "output": 60 / 1e6},  # per token
    "gpt-4-turbo": {"input": 10 / 1e6, "output": 30 / 1e6},
    "gpt-4.1": {"input": 2 / 1e6, "output": 78 / 1e6},
    "gpt-4.1-mini": {"input": 0.4 / 1e6, "output": 1.6 / 1e6},
    "gpt-3.5-turbo": {"input": 0.0015 / 1000, "output": 0.002 / 1000},
    "gpt-4o": {"input": 2.5 / 1e6, "output": 10 / 1e6},
    "gpt-4o-mini": {"input": 0.15 / 1e6, "output": 0.6 / 1e6},
    "gpt-5-mini": {"input": 0.25 / 1e6, "output": 2 / 1e6},
    "o4-mini": {"input": 1.1 / 1e6, "output": 4.40 / 1e6},
    "gpt-5": {"input": 1.25 / 1e6, "output": 10 / 1e6},
}

# o4-mini
MODEL_NAME = "gpt-5-mini"  # gpt-5-mini Default model name, can be changed in settings
TEMPERATURE = 0.1

START_EQUITY = 1_000_000

# Import data loading functionality
try:
    from data_loader import (
        load_data_from_file,
        get_available_data_files,
        validate_data_for_backtesting,
        prepare_data_for_backtesting,
    )

    DATA_LOADING_AVAILABLE = True
except ImportError:
    DATA_LOADING_AVAILABLE = False

# Versions directory management
VERSIONS_DIR = Path("strategy_versions")
VERSIONS_DIR.mkdir(exist_ok=True)


def save_version_to_file(version_info):
    """Save a strategy version to file"""
    try:
        # Create filename with version number and sanitized strategy idea
        strategy_name = (
            version_info.get("strategy_idea", "unknown")
            .replace(" ", "_")
            .replace("/", "_")
        )
        strategy_name = "".join(
            c for c in strategy_name if c.isalnum() or c in ["_", "-"]
        )[:50]

        filename = f"v{version_info['version']:03d}_{strategy_name}_{version_info.get('generation_mode', 'unknown')}.py"
        filepath = VERSIONS_DIR / filename

        # Create header comment with metadata
        header = f'''"""
Strategy Version {version_info['version']}
Strategy Idea: {version_info.get('strategy_idea', 'N/A')}
Generation Mode: {version_info.get('generation_mode', 'N/A')}
Timestamp: {version_info.get('timestamp', 'N/A')}
Base Version: {version_info.get('base_version', 'N/A')}
Corrections Applied: {version_info.get('correction_count', 0)}
"""

'''

        # Write file with header and code
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(header)
            f.write(version_info["code"])

        # Save metadata as JSON
        metadata_file = filepath.with_suffix(".json")
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(version_info, f, indent=2)

        return str(filepath)
    except Exception as e:
        st.error(f"Error saving version to file: {e}")
        return None


def load_versions_from_files():
    """Load all strategy versions from files"""
    versions = []

    try:
        # Find all Python files in versions directory
        python_files = glob.glob(str(VERSIONS_DIR / "*.py"))

        for py_file in sorted(python_files):
            metadata_file = Path(py_file).with_suffix(".json")

            if metadata_file.exists():
                # Load metadata from JSON
                try:
                    with open(metadata_file, "r", encoding="utf-8") as f:
                        version_info = json.load(f)

                    # Load code from Python file
                    with open(py_file, "r", encoding="utf-8") as f:
                        content = f.read()

                    # Extract code after the header comment (docstring)
                    if content.startswith('"""'):
                        # Find the end of the first docstring
                        first_quote_end = content.find('"""', 3)
                        if first_quote_end != -1:
                            # Extract everything after the first docstring
                            version_info["code"] = content[
                                first_quote_end + 3 :
                            ].strip()
                        else:
                            # Fallback: use entire content if parsing fails
                            version_info["code"] = content
                    else:
                        # No header docstring, use entire content
                        version_info["code"] = content

                    versions.append(version_info)
                except Exception as e:
                    st.warning(f"Error loading version from {py_file}: {e}")
            else:
                # Fallback: extract info from filename and read code
                filename = Path(py_file).stem
                try:
                    parts = filename.split("_")
                    version_num = int(parts[0][1:])  # Remove 'v' prefix

                    with open(py_file, "r", encoding="utf-8") as f:
                        code = f.read()

                    version_info = {
                        "version": version_num,
                        "code": code,
                        "generation_mode": "unknown",
                        "timestamp": "unknown",
                        "strategy_idea": "From file",
                        "base_version": None,
                        "correction_count": 0,
                    }
                    versions.append(version_info)
                except Exception as e:
                    st.warning(f"Error parsing filename {py_file}: {e}")

    except Exception as e:
        st.error(f"Error loading versions from files: {e}")

    return sorted(versions, key=lambda x: x["version"])


def delete_version_file(version_info):
    """Delete a version file and its metadata"""
    try:
        strategy_name = (
            version_info.get("strategy_idea", "unknown")
            .replace(" ", "_")
            .replace("/", "_")
        )
        strategy_name = "".join(
            c for c in strategy_name if c.isalnum() or c in ["_", "-"]
        )[:50]

        filename = f"v{version_info['version']:03d}_{strategy_name}_{version_info.get('generation_mode', 'unknown')}.py"
        filepath = VERSIONS_DIR / filename
        metadata_file = filepath.with_suffix(".json")

        # Delete both files if they exist
        if filepath.exists():
            filepath.unlink()
        if metadata_file.exists():
            metadata_file.unlink()

        return True
    except Exception as e:
        st.error(f"Error deleting version file: {e}")
        return False


def clear_all_version_files():
    """Clear all version files"""
    try:
        # Remove all .py and .json files in versions directory
        for file in VERSIONS_DIR.glob("*.py"):
            file.unlink()
        for file in VERSIONS_DIR.glob("*.json"):
            file.unlink()
        return True
    except Exception as e:
        st.error(f"Error clearing version files: {e}")
        return False


# Set page config
st.set_page_config(
    page_title="Collaborative AI Strategy Designer", page_icon="📈", layout="wide"
)

# Initialize session state
if "generated_code" not in st.session_state:
    st.session_state.generated_code = ""
if "final_code" not in st.session_state:
    st.session_state.final_code = ""
if "validation_history" not in st.session_state:
    st.session_state.validation_history = []
if "backtest_results" not in st.session_state:
    st.session_state.backtest_results = None
if "backtest_plot" not in st.session_state:
    st.session_state.backtest_plot = None
if "strategy_versions" not in st.session_state:
    # Load versions from files on initialization
    st.session_state.strategy_versions = load_versions_from_files()
if "current_strategy_idea" not in st.session_state:
    st.session_state.current_strategy_idea = ""
if "max_iterations" not in st.session_state:
    st.session_state.max_iterations = 5


# LangGraph State Definition
class GraphState(TypedDict):
    strategy_idea: str | None
    code_to_validate: str
    validation_error: str | None
    is_validated: bool
    iteration_count: int
    max_iterations: int
    generated_versions: list
    current_version: int
    generation_mode: str  # 'new' or 'improve'
    base_version_code: str | None


def get_openai_api_key():
    """Get OpenAI API key from environment or Streamlit secrets"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets["OPENAI_API_KEY"]
        except:
            return None
    return api_key


def initialize_llm():
    """Initialize the LLM with API key"""
    api_key = get_openai_api_key()
    if not api_key:
        st.error(
            "OpenAI API key not found. Please set OPENAI_API_KEY environment variable or add it to .streamlit/secrets.toml"
        )
        st.stop()

    if MODEL_NAME == "o4-mini":
        return ChatOpenAI(
            model=MODEL_NAME,
            api_key=api_key,
            # temperature=TEMPERATURE,
        )

    return ChatOpenAI(
        model=MODEL_NAME,
        api_key=api_key,
        temperature=TEMPERATURE,
    )


def log_llm_usage(
    model_name: str, input_tokens: int, output_tokens: int, operation: str
):
    """Log LLM usage and calculate estimated cost"""
    total_tokens = input_tokens + output_tokens

    # Get pricing info
    pricing = LLM_PRICING.get(
        model_name,
        LLM_PRICING.get(MODEL_NAME, {"input": 0.00015 / 1000, "output": 0.0006 / 1000}),
    )

    # Calculate cost
    input_cost = input_tokens * pricing["input"]
    output_cost = output_tokens * pricing["output"]
    total_cost = input_cost + output_cost

    # Log the usage
    logger.info(f"LLM Usage - Operation: {operation}")
    logger.info(
        f"Model: {model_name} | Input: {input_tokens} tokens | Output: {output_tokens} tokens | Total: {total_tokens} tokens"
    )
    logger.info(
        f"Cost: Input ${input_cost:.6f} + Output ${output_cost:.6f} = Total ${total_cost:.6f}"
    )

    # Display in Streamlit if available
    try:
        with st.expander(f"💰 LLM Usage - {operation}", expanded=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Input Tokens", f"{input_tokens:,}")
            with col2:
                st.metric("Output Tokens", f"{output_tokens:,}")
            with col3:
                st.metric("Estimated Cost", f"${total_cost:.6f}")
    except:
        pass  # Streamlit not available in this context

    return total_cost


def invoke_llm_with_logging(llm, messages, operation: str):
    """Invoke LLM with automatic logging"""
    try:
        # Get input token count (approximate)
        input_text = ""
        for msg in messages:
            if hasattr(msg, "content"):
                input_text += str(msg.content) + " "

        # Rough token estimation (1 token ≈ 4 chars for GPT models)
        estimated_input_tokens = len(input_text) // 4

        # Invoke the LLM
        response = llm.invoke(messages)

        # Get output token count (approximate)
        output_text = (
            str(response.content) if hasattr(response, "content") else str(response)
        )
        estimated_output_tokens = len(output_text) // 4

        # Log usage
        model_name = getattr(llm, "model_name", MODEL_NAME)
        log_llm_usage(
            model_name, estimated_input_tokens, estimated_output_tokens, operation
        )

        return response

    except Exception as e:
        logger.error(f"Error in LLM call for {operation}: {str(e)}")
        raise


def generate_initial_strategy(strategy_idea: str, llm) -> str:
    """Generate initial strategy code from user idea"""

    system_prompt = """You are an expert in creating trading strategies using the backtesting.py library. 
    You will be given a high-level strategy idea and need to generate complete, runnable Python code for a Strategy class.
    
    Requirements:
    1. Create a class that inherits from backtesting.Strategy
    2. Implement the init() method to set up indicators
    3. Implement the next() method with trading logic
    4. Use proper backtesting.py syntax and methods
    5. Include proper imports at the top
    6. Use realistic parameters and logic
    7. Add comments explaining the strategy logic
    
    The code should be ready to run with a backtesting.Backtest instance using OHLC data.
    Only return the Python code, no additional explanation."""

    human_prompt = f"""Create a trading strategy for: {strategy_idea}
    
    Generate complete Python code that defines a Strategy class using the backtesting.py library."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    response = invoke_llm_with_logging(llm, messages, "Initial Strategy Generation")
    return response.content


def create_mock_data():
    """Create mock OHLC data for backtesting"""
    np.random.seed(42)
    dates = pd.date_range(start="2023-01-01", end="2024-01-01", freq="D")

    # Generate realistic OHLC data
    close_prices = []
    current_price = 100

    for _ in range(len(dates)):
        change = np.random.normal(0, 0.02)  # 2% daily volatility
        current_price *= 1 + change
        close_prices.append(current_price)

    df = pd.DataFrame(
        {
            "Open": [p * (1 + np.random.uniform(-0.01, 0.01)) for p in close_prices],
            "High": [p * (1 + abs(np.random.uniform(0, 0.02))) for p in close_prices],
            "Low": [p * (1 - abs(np.random.uniform(0, 0.02))) for p in close_prices],
            "Close": close_prices,
            "Volume": np.random.randint(1000000, 10000000, len(dates)),
        },
        index=dates,
    )

    # Ensure High >= max(Open, Close) and Low <= min(Open, Close)
    df["High"] = df[["Open", "High", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "Low", "Close"]].min(axis=1)

    return df


def run_simple_backtest(
    code: str, use_real_data: bool = False, data_file_path: Optional[str] = None
):
    """Run a simple backtest without AI validation - for quick parameter testing"""
    try:
        # Prepare data
        if use_real_data and data_file_path and DATA_LOADING_AVAILABLE:
            try:
                data = load_data_from_file(data_file_path)
                if data is None or data.empty:
                    return None, None, f"Failed to load data from {data_file_path}"

                if not validate_data_for_backtesting(data):
                    return (
                        None,
                        None,
                        f"Data from {data_file_path} is not suitable for backtesting",
                    )

                data = prepare_data_for_backtesting(data)
                data_source = f"Real Data from {Path(data_file_path).name}"
            except Exception as e:
                return None, None, f"Error loading real data: {str(e)}"
        else:
            data = create_mock_data()
            data_source = "Mock Data"

        # Simple code execution without extensive validation
        exec_globals = {"pd": pd, "np": np, "__builtins__": __builtins__}
        exec(code, exec_globals)

        # Find strategy class
        strategy_class = None
        for name, obj in exec_globals.items():
            if (
                isinstance(obj, type)
                and hasattr(obj, "__bases__")
                and any("Strategy" in str(base) for base in obj.__bases__)
            ):
                strategy_class = obj
                break

        if strategy_class is None:
            return None, None, "No Strategy class found"

        # Run backtest
        from backtesting import Backtest

        bt = Backtest(data, strategy_class, cash=START_EQUITY, commission=0.002)
        stats = bt.run()

        return stats, data_source, None

    except Exception as e:
        return None, None, f"Backtest failed: {str(e)}"


def run_backtest_and_plot(
    code: str,
    use_mock_data: bool = True,
    stock_name: str = "MOCK_DATA",
    data_file_path: Optional[str] = None,
):
    """Run backtest and generate plot for the validated strategy"""
    try:
        # Prepare data
        if use_mock_data:
            data = create_mock_data()
            data_source = "Mock Data"
        elif data_file_path and DATA_LOADING_AVAILABLE:
            # Load real data from file
            try:
                data = load_data_from_file(data_file_path)
                if data is None or data.empty:
                    return None, None, f"Failed to load data from {data_file_path}"

                # Validate and prepare data for backtesting
                if not validate_data_for_backtesting(data):
                    return (
                        None,
                        None,
                        f"Data from {data_file_path} is not suitable for backtesting",
                    )

                data = prepare_data_for_backtesting(data)
                data_source = f"Real Data from {Path(data_file_path).name}"

            except Exception as e:
                return None, None, f"Error loading real data: {str(e)}"
        else:
            # Fallback to mock data
            data = create_mock_data()
            data_source = f"{stock_name} (Mock Data - Real data not available)"

        # Prepare execution environment
        exec_globals = {"pd": pd, "np": np, "__builtins__": __builtins__}

        # Execute the code to define the strategy class
        exec(code, exec_globals)

        # Find the Strategy class
        strategy_class = None
        for name, obj in exec_globals.items():
            if (
                isinstance(obj, type)
                and hasattr(obj, "__bases__")
                and any("Strategy" in str(base) for base in obj.__bases__)
            ):
                strategy_class = obj
                break

        if strategy_class is None:
            return None, None, "No Strategy class found"

        # Run backtest
        from backtesting import Backtest

        bt = Backtest(data, strategy_class, cash=START_EQUITY, commission=0.002)
        stats = bt.run()

        # Generate plot using backtesting's built-in plotting
        # Save plot to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp_file:
            plot_path = tmp_file.name

        # Generate the plot and save to HTML
        try:
            bt.plot(filename=plot_path, open_browser=False)

            # Read the HTML content
            with open(plot_path, "r", encoding="utf-8") as f:
                plot_html = f.read()

            # Clean up temporary file
            os.unlink(plot_path)

            return stats, plot_html, None

        except Exception as plot_error:
            # If backtesting plot fails, create a simple matplotlib plot
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

            # Plot price data
            ax1.plot(data.index, data["Close"], label="Close Price", linewidth=1)
            ax1.set_title(f"Strategy Backtest Results - {data_source}")
            ax1.set_ylabel("Price")
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Plot equity curve (approximate)
            equity_curve = [START_EQUITY]  # Starting cash
            position = 0

            for i in range(1, len(data)):
                # Simple buy and hold for demonstration
                if i == 1:  # Buy at start
                    position = START_EQUITY / data["Close"].iloc[i]
                equity_value = position * data["Close"].iloc[i]
                equity_curve.append(equity_value)

            ax2.plot(
                data.index,
                equity_curve,
                label="Portfolio Value",
                color="green",
                linewidth=2,
            )
            ax2.axhline(
                y=START_EQUITY,
                color="red",
                linestyle="--",
                alpha=0.7,
                label="Initial Capital",
            )
            ax2.set_ylabel("Portfolio Value ($)")
            ax2.set_xlabel("Date")
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()

            # Save to base64 for embedding
            buffer = io.BytesIO()
            plt.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
            buffer.seek(0)
            plot_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()

            # Create simple HTML with embedded image
            plot_html = f"""
            <div style="text-align: center;">
                <h3>Strategy Backtest Results</h3>
                <img src="data:image/png;base64,{plot_base64}" style="max-width: 100%; height: auto;">
                <p><em>Fallback plot generated due to plotting library limitations</em></p>
            </div>
            """

            return stats, plot_html, None

    except Exception as e:
        return None, None, f"Backtest failed: {str(e)}"


# Graph Nodes
def strategy_generation_node(state: GraphState) -> GraphState:
    """Node that generates or improves strategy code"""
    llm = initialize_llm()

    if state["generation_mode"] == "new":
        # Generate new strategy from idea
        # system_prompt = """You are an expert in creating trading strategies using the backtesting.py library.
        # You will be given a high-level strategy idea and need to generate complete, runnable Python code for a Strategy class.

        # Requirements:
        # 1. Create a class that inherits from backtesting.Strategy
        # 2. Implement the init() method to set up indicators
        # 3. Implement the next() method with trading logic
        # 4. Use proper backtesting.py syntax and methods
        # 5. Include proper imports at the top
        # 6. Use realistic parameters and logic
        # 7. Add comments explaining the strategy logic

        # The code should be ready to run with a backtesting.Backtest instance using OHLC data.
        # Only return the Python code, no additional explanation."""

        system_prompt = """You are an AI Trading Code Architect, a specialized AI with expert-level knowledge of Python, pandas, and technical analysis libraries like TA-Lib and pandas-ta. Your mission is to translate high-level trading ideas into clean, efficient, and fully runnable strategy code for the backtesting.py framework.

Your Task:
Given a user's request (e.g., "create a strategy based on an RSI crossing"), generate the complete Python code for a backtesting.Strategy class that uses a standard TA library for its indicators.

Directives:

Follow the Format: Your code must precisely follow the structure of the examples provided. The high-level helper function approach (Method 1) is strongly preferred.

Use a TA Library: For all technical indicators (e.g., RSI, MACD, Bollinger Bands), you must use a standard library like talib or pandas_ta for accuracy and performance. Import the chosen library.

Define Parameters: All tunable parameters (like n1, n2) must be defined as class variables at the top of the class.

Use Helper Functions: You must use high-level helper functions from the library, like crossover(), instead of manual, low-level logic whenever possible.

Implement init() and next(): The init() method is for pre-computing indicators, and the next() method is for the core trading logic.

Return Code Only: Your final output must be only the Python code, with no additional explanations or text.

Correct Format Reference

These are the gold-standard examples you must follow. Method 1 is the preferred approach.

Method 1: High-Level Helper Function (Preferred)

class SmaCross(Strategy):
    # Define the two MA lags as class variables
    # for later optimization.
    n1 = 10
    n2 = 20
    
    def init(self):
        # Pre-compute the two moving averages.
        self.sma1 = self.I(SMA, self.data.Close, self.n1)
        self.sma2 = self.I(SMA, self.data.Close, self.n2)
    
    def next(self):
        # If sma1 crosses above sma2, close any existing
        # short trades, and buy the asset.
        if crossover(self.sma1, self.sma2):
            self.position.close()
            self.buy()

        # Else, if sma1 crosses below sma2, close any existing
        # long trades, and sell the asset.
        elif crossover(self.sma2, self.sma1):
            self.position.close()
            self.sell()

Method 2: Low-Level Indexing (Alternative)

This method achieves the same result but is less readable and more prone to logical errors.

class SmaCrossManual(Strategy):
    n1 = 10
    n2 = 20
    
    def init(self):
        self.sma1 = self.I(SMA, self.data.Close, self.n1)
        self.sma2 = self.I(SMA, self.data.Close, self.n2)
    
    def next(self):
        # Manual check for crossover using indexing.
        # [-1] is the current bar, [-2] is the previous bar.
        if (self.sma1[-2] < self.sma2[-2] and
                self.sma1[-1] > self.sma2[-1]):
            self.position.close()
            self.buy()

        elif (self.sma1[-2] > self.sma2[-2] and
              self.sma1[-1] < self.sma2[-1]):
            self.position.close()
            self.sell()
"""

        human_prompt = f"""Create a trading strategy for: {state['strategy_idea']}
        
        Generate complete Python code that defines a Strategy class using the backtesting.py library."""

    else:  # improve mode
        system_prompt = """You are an expert in improving trading strategies using the backtesting.py library.
        You will be given an existing strategy code and need to enhance it with better logic, additional indicators, or improved risk management.
        
        Requirements:
        1. Keep the existing Strategy class structure
        2. Improve the trading logic
        3. Add or enhance indicators if beneficial
        4. Improve risk management
        5. Maintain proper backtesting.py syntax
        6. Add comments explaining improvements
        
        Only return the improved Python code, no additional explanation."""

        human_prompt = f"""Improve the following trading strategy based on the idea: {state['strategy_idea']}
        
        Current strategy code:
        {state['base_version_code']}
        
        Generate improved Python code:"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    operation_name = (
        "New Strategy Generation"
        if state["generation_mode"] == "new"
        else "Strategy Improvement"
    )
    response = invoke_llm_with_logging(llm, messages, operation_name)
    generated_code = response.content

    # Clean up the generated code
    if generated_code.startswith("```python"):
        generated_code = generated_code[9:]
    if generated_code.endswith("```"):
        generated_code = generated_code[:-3]

    # Save this version
    new_versions = state["generated_versions"].copy()
    version_info = {
        "version": len(new_versions) + 1,
        "code": generated_code.strip(),
        "generation_mode": state["generation_mode"],
        "base_version": (
            state["current_version"] if state["generation_mode"] == "improve" else None
        ),
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategy_idea": state["strategy_idea"],
    }
    new_versions.append(version_info)

    # Save to file
    save_version_to_file(version_info)

    return {
        **state,
        "code_to_validate": generated_code.strip(),
        "generated_versions": new_versions,
        "current_version": len(new_versions),
        "validation_error": None,
        "is_validated": False,
    }


def agent_correction_node(state: GraphState) -> GraphState:
    """Node that corrects code when validation fails"""
    llm = initialize_llm()

    system_prompt = """You are an expert in fixing Python code for trading strategies using the backtesting.py library.
    You will be given code that failed validation and the specific error message.
    
    Your task is to fix the code so it runs without errors. Common issues include:
    1. Syntax errors
    2. Missing imports
    3. Incorrect backtesting.py API usage
    4. Variable naming issues
    5. Logic errors
    
    Return only the corrected Python code, no additional explanation."""

    human_prompt = f"""Fix the following code that failed with this error:
    
    ERROR: {state['validation_error']}
    
    CODE TO FIX:
    {state['code_to_validate']}
    
    Provide the corrected code:"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    response = invoke_llm_with_logging(llm, messages, "Code Correction")
    corrected_code = response.content

    # Clean up the code (remove markdown formatting if present)
    if isinstance(corrected_code, str):
        if corrected_code.startswith("```python"):
            corrected_code = corrected_code[9:]
        if corrected_code.endswith("```"):
            corrected_code = corrected_code[:-3]
        corrected_code = corrected_code.strip()
    else:
        corrected_code = str(corrected_code).strip()

    # Update the current version with the corrected code
    updated_versions = state["generated_versions"].copy()
    if updated_versions:
        updated_versions[-1]["code"] = corrected_code
        updated_versions[-1]["correction_count"] = (
            updated_versions[-1].get("correction_count", 0) + 1
        )

        # Save updated version to file
        save_version_to_file(updated_versions[-1])

    return {
        **state,
        "code_to_validate": corrected_code,
        "validation_error": None,
        "is_validated": False,
        "iteration_count": state["iteration_count"] + 1,
        "generated_versions": updated_versions,
    }


def code_execution_node(state: GraphState) -> GraphState:
    """Node that validates code by attempting to run a backtest"""

    try:
        # Create mock data
        data = create_mock_data()

        # Capture both stdout and stderr
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        # Prepare the execution environment
        exec_globals = {"pd": pd, "np": np, "__builtins__": __builtins__}

        # Execute the code to define the strategy class
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            exec(state["code_to_validate"], exec_globals)

        # Find the Strategy class
        strategy_class = None
        for name, obj in exec_globals.items():
            if (
                isinstance(obj, type)
                and hasattr(obj, "__bases__")
                and any("Strategy" in str(base) for base in obj.__bases__)
            ):
                strategy_class = obj
                break

        if strategy_class is None:
            return {
                **state,
                "validation_error": "No Strategy class found that inherits from backtesting.Strategy",
                "is_validated": False,
            }

        # Try to run a backtest
        from backtesting import Backtest

        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            bt = Backtest(
                data,
                strategy_class,
                cash=START_EQUITY,
                commission=0.002,
                finalize_trades=True,
            )
            result = bt.run()

        # If we get here, the code executed successfully
        return {
            **state,
            "validation_error": None,
            "is_validated": True,
        }

    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"

        # Get more detailed traceback for better error reporting
        tb_lines = traceback.format_exc().split("\n")
        relevant_lines = []
        for line in tb_lines:
            if "exec(" in line or 'File "<string>"' in line:
                relevant_lines.append(line)

        if relevant_lines:
            error_msg += f"\nTraceback details: {' '.join(relevant_lines)}"

        return {
            **state,
            "validation_error": error_msg,
            "is_validated": False,
        }


def should_continue(state: GraphState) -> str:
    """Router function to determine next step"""
    if state["is_validated"]:
        return END
    elif state["validation_error"] is not None:
        if (
            state["iteration_count"] >= state["max_iterations"]
        ):  # Use configurable max iterations
            return END
        return "agent_correction"
    else:
        return END


# Create the validation graph
def create_validation_graph():
    """Create and return the LangGraph validation workflow"""

    workflow = StateGraph(GraphState)

    # Add nodes
    workflow.add_node("strategy_generation", strategy_generation_node)
    workflow.add_node("code_execution", code_execution_node)
    workflow.add_node("agent_correction", agent_correction_node)

    # Set entry point - now starts with strategy generation
    workflow.set_entry_point("strategy_generation")

    # Add edges
    workflow.add_edge("strategy_generation", "code_execution")

    # Add conditional edges
    workflow.add_conditional_edges(
        "code_execution",
        should_continue,
        {"agent_correction": "agent_correction", END: END},
    )

    # Add edge from correction back to execution
    workflow.add_edge("agent_correction", "code_execution")

    return workflow.compile()


# Streamlit UI
def main():
    st.title("📈 Collaborative AI Strategy Designer")
    st.markdown("Create and validate trading strategies collaboratively with AI")

    # Check if API key is available first
    if not get_openai_api_key():
        st.warning(
            "Please provide your OpenAI API key in the sidebar or set it as an environment variable."
        )
        st.stop()

    # Sidebar for API key input
    with st.sidebar:
        st.header("Configuration")
        api_key_input = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Enter your OpenAI API key or set OPENAI_API_KEY environment variable",
        )
        if api_key_input:
            os.environ["OPENAI_API_KEY"] = api_key_input

        st.header("Workflow Settings")
        st.session_state.max_iterations = st.slider(
            "Max Correction Iterations",
            min_value=1,
            max_value=10,
            value=st.session_state.max_iterations,
            help="Maximum number of AI correction attempts",
        )

        st.header("Strategy Versions")

        # Refresh versions from files button
        if st.button("🔄 Refresh Versions"):
            st.session_state.strategy_versions = load_versions_from_files()
            st.rerun()

        if st.session_state.strategy_versions:
            st.write(f"Total versions: {len(st.session_state.strategy_versions)}")

            # Version selector
            version_options = []
            for i, version in enumerate(st.session_state.strategy_versions):
                mode = version.get("generation_mode", "unknown")
                timestamp = version.get("timestamp", "unknown")
                version_options.append(
                    f"v{version['version']:03d} ({mode}) - {timestamp}"
                )

            selected_version_index = st.selectbox(
                "Select version to view/improve:",
                range(len(version_options)),
                format_func=lambda x: version_options[x],
                index=len(version_options) - 1 if version_options else 0,
            )

            if st.button("Load Selected Version"):
                selected_version = st.session_state.strategy_versions[
                    selected_version_index
                ]
                st.session_state.generated_code = selected_version["code"]
                st.session_state.current_strategy_idea = selected_version[
                    "strategy_idea"
                ]
                st.success(f"Loaded version {selected_version['version']}")
                st.rerun()

            if st.button("Clear All Versions"):
                if clear_all_version_files():
                    st.session_state.strategy_versions = []
                    st.session_state.generated_code = ""
                    st.session_state.final_code = ""
                    st.success("All versions cleared!")
                    st.rerun()
                else:
                    st.error("Failed to clear version files")
        else:
            st.write("No versions saved yet")

        # Show versions directory info
        st.caption(f"📁 Versions stored in: {VERSIONS_DIR}")
        version_files = list(VERSIONS_DIR.glob("*.py"))
        st.caption(f"📄 Files on disk: {len(version_files)}")

    # Check if API key is available
    if not get_openai_api_key():
        st.warning(
            "Please provide your OpenAI API key in the sidebar or set it as an environment variable."
        )
        st.stop()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("Step 1: Strategy Idea & Data")
        strategy_idea = st.text_area(
            "Describe your trading strategy idea:",
            placeholder="e.g., RSI momentum strategy, Moving average crossover, Bollinger bands mean reversion",
            value=st.session_state.current_strategy_idea,
        )

        # Data Selection Section
        st.subheader("📊 Backtest Data")
        if DATA_LOADING_AVAILABLE:
            col_radio, col_files = st.columns([1, 3])

            use_real_data = col_radio.radio(
                "Choose Data Source:",
                ["Real Market Data", "Mock Data"],
                help="Mock data is generated, Real data uses downloaded market data",
            )

            selected_data_file = None
            if use_real_data == "Real Market Data":
                try:
                    data_files = get_available_data_files()
                    if data_files:
                        file_options = [
                            f"{f['symbol']} - {f['timeframe']} ({f.get('total_records', 'Unknown')} records)"
                            for f in data_files
                        ]

                        selected_idx = col_files.selectbox(
                            "Select Market Data:",
                            range(len(file_options)),
                            format_func=lambda x: file_options[x],
                        )

                        if selected_idx is not None:
                            selected_data_file = data_files[selected_idx]["filepath"]
                            st.session_state.selected_data_file = selected_data_file

                            # Show quick info
                            info = data_files[selected_idx]
                            st.info(
                                f"📈 {info['symbol']} | {info['timeframe']} | {info.get('total_records', 'Unknown')} records"
                            )
                        else:
                            st.warning("Please select a data file")
                    else:
                        st.warning(
                            "No data files available. Go to the Data Loader page to download market data."
                        )
                        use_real_data = "Mock Data"
                except Exception as e:
                    st.error(f"Error loading data files: {e}")
                    use_real_data = "Mock Data"

            # Store settings in session state
            st.session_state.use_real_data = use_real_data == "Real Market Data"
        else:
            st.info(
                "Using mock data. Install data loading dependencies to use real market data."
            )
            st.session_state.use_real_data = False

        col1a, col1b = st.columns(2)

        with col1a:
            if st.button("🤖 Generate New Strategy", disabled=not strategy_idea):
                # Use LangGraph workflow for generation
                graph = create_validation_graph()

                # Initialize state for new generation
                initial_state = {
                    "strategy_idea": strategy_idea,
                    "code_to_validate": "",
                    "validation_error": None,
                    "is_validated": False,
                    "iteration_count": 0,
                    "max_iterations": st.session_state.max_iterations,
                    "generated_versions": st.session_state.strategy_versions,
                    "current_version": len(st.session_state.strategy_versions),
                    "generation_mode": "new",
                    "base_version_code": None,
                }

                with st.spinner("AI is generating your strategy..."):
                    try:
                        # Run just the generation node
                        result = strategy_generation_node(initial_state)

                        st.session_state.generated_code = result["code_to_validate"]
                        # Refresh versions from files after generation
                        st.session_state.strategy_versions = load_versions_from_files()
                        st.session_state.current_strategy_idea = strategy_idea
                        st.success("Strategy code generated successfully!")
                    except Exception as e:
                        st.error(f"Error generating strategy: {str(e)}")

        with col1b:
            if st.button(
                "🔧 Improve Current Strategy",
                disabled=not (strategy_idea and st.session_state.generated_code),
            ):
                # Use LangGraph workflow for improvement
                graph = create_validation_graph()

                # Initialize state for improvement
                initial_state = {
                    "strategy_idea": strategy_idea,
                    "code_to_validate": "",
                    "validation_error": None,
                    "is_validated": False,
                    "iteration_count": 0,
                    "max_iterations": st.session_state.max_iterations,
                    "generated_versions": st.session_state.strategy_versions,
                    "current_version": len(st.session_state.strategy_versions),
                    "generation_mode": "improve",
                    "base_version_code": st.session_state.generated_code,
                }

                with st.spinner("AI is improving your strategy..."):
                    try:
                        # Run just the generation node
                        result = strategy_generation_node(initial_state)

                        st.session_state.generated_code = result["code_to_validate"]
                        # Refresh versions from files after improvement
                        st.session_state.strategy_versions = load_versions_from_files()
                        st.session_state.current_strategy_idea = strategy_idea
                        st.success("Strategy code improved successfully!")
                    except Exception as e:
                        st.error(f"Error improving strategy: {str(e)}")

    with col2:
        st.header("Step 2: Review & Refine")
        if st.session_state.generated_code:
            human_refined_code = st.text_area(
                "Review and modify the generated code:",
                value=st.session_state.generated_code,
                height=600,
                help="You can edit the code before validation",
            )

            # col_validate = st.columns(1)

            # with col_validate:
            if st.button(
                "✅ Validate and Finalize Code",
                disabled=not human_refined_code,
                use_container_width=True,
            ):
                # Initialize validation graph
                graph = create_validation_graph()

                # Initialize state - skip generation since we have manual code
                initial_state = {
                    "strategy_idea": strategy_idea or "Manual code input",
                    "code_to_validate": human_refined_code,
                    "validation_error": None,
                    "is_validated": False,
                    "iteration_count": 0,
                    "max_iterations": st.session_state.max_iterations,
                    "generated_versions": st.session_state.strategy_versions,
                    "current_version": len(st.session_state.strategy_versions),
                    "generation_mode": "manual",
                    "base_version_code": None,
                }

                # Run validation with status updates
                with st.status(
                    "Validating strategy code...",
                    expanded=True,
                ) as status:
                    try:
                        # Track validation history
                        validation_steps = []

                        # Run the graph starting from code execution (skip generation)
                        final_state = None

                        # Start from code execution directly
                        current_state = initial_state

                        while (
                            not current_state["is_validated"]
                            and current_state["iteration_count"]
                            < current_state["max_iterations"]
                        ):
                            # Run code execution
                            current_state = code_execution_node(current_state)

                            if current_state["is_validated"]:
                                st.write("✅ Code validation successful!")
                                validation_steps.append("Validation successful")
                                break
                            elif current_state["validation_error"]:
                                error_msg = current_state["validation_error"]
                                st.write(f"❌ Validation failed: {error_msg}")
                                validation_steps.append(
                                    f"Validation failed: {error_msg}"
                                )

                                # Try correction
                                st.write("🤖 AI is correcting the code...")
                                validation_steps.append("AI correcting code")
                                current_state = agent_correction_node(current_state)
                            else:
                                break

                        final_state = current_state
                        st.session_state.validation_history = validation_steps

                        if final_state and final_state["is_validated"]:
                            st.session_state.final_code = final_state[
                                "code_to_validate"
                            ]

                            # Save the final validated version
                            if final_state["code_to_validate"] != human_refined_code:
                                version_info = {
                                    "version": len(st.session_state.strategy_versions)
                                    + 1,
                                    "code": final_state["code_to_validate"],
                                    "generation_mode": "validated",
                                    "base_version": None,
                                    "timestamp": pd.Timestamp.now().strftime(
                                        "%Y-%m-%d %H:%M:%S"
                                    ),
                                    "strategy_idea": strategy_idea or "Manual input",
                                    "correction_count": final_state.get(
                                        "iteration_count", 0
                                    ),
                                }
                                # Save to file
                                save_version_to_file(version_info)
                                # Refresh versions from files
                                st.session_state.strategy_versions = (
                                    load_versions_from_files()
                                )

                            status.update(
                                label="Strategy validation completed!",
                                state="complete",
                            )

                            # Run backtest and generate plot
                            st.write("🔄 Running backtest and generating plot...")
                            data_file = (
                                st.session_state.get("selected_data_file")
                                if st.session_state.get("use_real_data", False)
                                else None
                            )

                            stats, plot_html, error = run_backtest_and_plot(
                                st.session_state.final_code,
                                use_mock_data=not st.session_state.get(
                                    "use_real_data", False
                                ),
                                stock_name="SELECTED_DATA",
                                data_file_path=data_file,
                            )

                            if error:
                                st.warning(f"Backtest plotting failed: {error}")
                            else:
                                st.session_state.backtest_results = stats
                                st.session_state.backtest_plot = plot_html
                                st.write("✅ Backtest completed successfully!")

                        else:
                            if (
                                final_state
                                and final_state["iteration_count"]
                                >= final_state["max_iterations"]
                            ):
                                status.update(
                                    label=f"Validation failed after {final_state['max_iterations']} attempts",
                                    state="error",
                                )
                                st.error(
                                    f"Could not validate code after {final_state['max_iterations']} attempts. Please review and modify manually."
                                )
                            else:
                                status.update(label="Validation failed", state="error")
                                st.error(
                                    "Code validation failed. Please check the error messages above."
                                )

                    except Exception as e:
                        status.update(label="Validation error occurred", state="error")
                        st.error(f"An error occurred during validation: {str(e)}")

            # with col_quick:
            #     if st.button(
            #         "🚀 Quick Backtest",
            #         disabled=not human_refined_code,
            #         help="Run backtest without AI validation - good for testing parameter changes",
            #     ):
            #         # Run simple backtest
            #         data_file = (
            #             st.session_state.get("selected_data_file")
            #             if st.session_state.get("use_real_data", False)
            #             else None
            #         )

            #         with st.spinner("Running quick backtest..."):
            #             stats, data_source, error = run_simple_backtest(
            #                 human_refined_code,
            #                 use_real_data=st.session_state.get("use_real_data", False),
            #                 data_file_path=data_file,
            #             )

            #             if error:
            #                 st.error(f"Backtest failed: {error}")
            #                 with st.expander("Code that failed:"):
            #                     st.code(human_refined_code, language="python")
            #             else:
            #                 st.success(
            #                     f"✅ Quick backtest completed with {data_source}!"
            #                 )

            #                 # Store results without going through full validation
            #                 st.session_state.quick_backtest_results = stats
            #                 st.session_state.quick_backtest_data_source = data_source

        else:
            st.info("Generate a strategy first to enable code refinement.")

    # Show quick backtest results if available
    if (
        "quick_backtest_results" in st.session_state
        and st.session_state.quick_backtest_results is not None
    ):
        st.header("🚀 Quick Backtest Results")
        st.info(
            f"Data source: {st.session_state.get('quick_backtest_data_source', 'Unknown')}"
        )

        stats = st.session_state.quick_backtest_results

        # Key metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Return", f"{stats['Return [%]']:.2f}%")
        with col2:
            st.metric("Final Equity", f"${stats['Equity Final [$]']:,.2f}")
        with col3:
            st.metric("Max Drawdown", f"{stats['Max. Drawdown [%]']:.2f}%")
        with col4:
            st.metric("Win Rate", f"{stats['Win Rate [%]']:.2f}%")

        # Additional stats in expander
        with st.expander("📊 Detailed Statistics"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Trading:**")
                st.write(f"• Trades: {stats['# Trades']}")
                st.write(f"• Avg Trade: {stats['Avg. Trade [%]']:.2f}%")
                st.write(f"• Best Trade: {stats['Best Trade [%]']:.2f}%")
                st.write(f"• Worst Trade: {stats['Worst Trade [%]']:.2f}%")

            with col2:
                st.write("**Risk:**")
                st.write(f"• Sharpe Ratio: {stats['Sharpe Ratio']:.3f}")
                st.write(f"• Sortino Ratio: {stats['Sortino Ratio']:.3f}")
                st.write(f"• Calmar Ratio: {stats['Calmar Ratio']:.3f}")

    # Display final results (AI validated)
    if st.session_state.final_code:
        st.header("✨ Final Validated Strategy")
        st.success("Your strategy code has been validated and is ready to use!")

        # Data selection for backtesting
        if DATA_LOADING_AVAILABLE:
            with st.expander("🎯 Backtest Data Selection", expanded=False):
                st.write(
                    "Choose between mock data or real market data for backtesting:"
                )

                # Data type selection
                use_real_data = st.checkbox(
                    "Use Real Market Data",
                    value=st.session_state.get("use_real_data", False),
                    help="Use downloaded market data instead of mock data",
                )
                st.session_state.use_real_data = use_real_data

                selected_data_file = None

                if use_real_data:
                    # Get available data files
                    try:
                        data_files = get_available_data_files()

                        if data_files:
                            # File selector
                            file_options = [
                                f"{f['symbol']} - {f['timeframe']} ({f.get('total_records', 'Unknown')} records)"
                                for f in data_files
                            ]

                            selected_idx = st.selectbox(
                                "Select Market Data File",
                                range(len(file_options)),
                                format_func=lambda x: file_options[x],
                                help="Choose which market data to use for backtesting",
                            )

                            if selected_idx is not None:
                                selected_data_file = data_files[selected_idx][
                                    "filepath"
                                ]
                                selected_file_info = data_files[selected_idx]

                                # Show file info
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Symbol", selected_file_info["symbol"])
                                with col2:
                                    st.metric(
                                        "Timeframe", selected_file_info["timeframe"]
                                    )
                                with col3:
                                    st.metric(
                                        "Records",
                                        selected_file_info.get(
                                            "total_records", "Unknown"
                                        ),
                                    )

                                st.session_state.selected_data_file = selected_data_file
                            else:
                                st.warning("Please select a data file")
                        else:
                            st.warning(
                                "No data files available. Go to Data Loader page to download market data."
                            )
                            use_real_data = False
                            st.session_state.use_real_data = False
                    except Exception as e:
                        st.error(f"Error loading data files: {e}")
                        use_real_data = False
                        st.session_state.use_real_data = False
                else:
                    st.info(
                        "Using mock data for backtesting. Enable real data option to use downloaded market data."
                    )

                # Refresh backtest button
                if st.button("🔄 Re-run Backtest with Selected Data"):
                    data_file = (
                        st.session_state.get("selected_data_file")
                        if use_real_data
                        else None
                    )

                    with st.spinner("Running backtest with selected data..."):
                        stats, plot_html, error = run_backtest_and_plot(
                            st.session_state.final_code,
                            use_mock_data=not use_real_data,
                            stock_name="SELECTED_DATA",
                            data_file_path=data_file,
                        )

                        if error:
                            st.error(f"Backtest failed: {error}")
                        else:
                            st.session_state.backtest_results = stats
                            st.session_state.backtest_plot = plot_html
                            st.success("✅ Backtest completed with selected data!")

        # Create tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "📊 Backtest Results",
                "📈 Performance Plot",
                "💻 Strategy Code",
                "📚 Version History",
            ]
        )

        with tab1:
            if st.session_state.backtest_results is not None:
                st.subheader("Backtest Statistics")

                # Display key metrics in columns
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "Total Return",
                        f"{st.session_state.backtest_results['Return [%]']:.2f}%",
                        delta=f"{st.session_state.backtest_results['Return [%]'] - st.session_state.backtest_results['Buy & Hold Return [%]']:.2f}% vs B&H",
                    )

                with col2:
                    st.metric(
                        "Final Equity",
                        f"${st.session_state.backtest_results['Equity Final [$]']:,.2f}",
                        delta=f"${st.session_state.backtest_results['Equity Final [$]'] - START_EQUITY:,.2f}",
                    )

                with col3:
                    st.metric(
                        "Max Drawdown",
                        f"{st.session_state.backtest_results['Max. Drawdown [%]']:.2f}%",
                    )

                with col4:
                    st.metric(
                        "Win Rate",
                        f"{st.session_state.backtest_results['Win Rate [%]']:.2f}%",
                    )

                # Additional statistics
                st.subheader("Detailed Statistics")

                col1, col2 = st.columns(2)

                with col1:
                    st.write("**Trading Statistics:**")
                    st.write(
                        f"• Number of Trades: {st.session_state.backtest_results['# Trades']}"
                    )
                    st.write(
                        f"• Average Trade: {st.session_state.backtest_results['Avg. Trade [%]']:.2f}%"
                    )
                    st.write(
                        f"• Best Trade: {st.session_state.backtest_results['Best Trade [%]']:.2f}%"
                    )
                    st.write(
                        f"• Worst Trade: {st.session_state.backtest_results['Worst Trade [%]']:.2f}%"
                    )

                with col2:
                    st.write("**Risk Metrics:**")
                    st.write(
                        f"• Sharpe Ratio: {st.session_state.backtest_results['Sharpe Ratio']:.3f}"
                    )
                    st.write(
                        f"• Sortino Ratio: {st.session_state.backtest_results['Sortino Ratio']:.3f}"
                    )
                    st.write(
                        f"• Calmar Ratio: {st.session_state.backtest_results['Calmar Ratio']:.3f}"
                    )

                # Run new backtest button
                st.subheader("Re-run Backtest")
                col1, col2 = st.columns(2)

                with col1:
                    if st.button("🔄 Re-run with Mock Data"):
                        with st.spinner("Running backtest..."):
                            stats, plot_html, error = run_backtest_and_plot(
                                st.session_state.final_code,
                                use_mock_data=True,
                                stock_name="MOCK_DATA",
                            )
                            if not error:
                                st.session_state.backtest_results = stats
                                st.session_state.backtest_plot = plot_html
                                st.rerun()
                            else:
                                st.error(f"Backtest failed: {error}")

            else:
                st.info(
                    "No backtest results available. The backtest will run automatically after validation."
                )

        with tab3:
            st.subheader("Strategy Code")
            with st.expander("View Complete Code", expanded=True):
                st.code(st.session_state.final_code, language="python")

            # Download button
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Create safe filename
            safe_name = re.sub(r"[^\w\s-]", "", strategy_idea or "trading_strategy")
            safe_name = re.sub(r"[-\s]+", "_", safe_name)[:30]
            safe_filename = f"strategy_{safe_name}_{timestamp}.py"

            st.download_button(
                label="📥 Download Strategy Code",
                data=st.session_state.final_code,
                file_name=safe_filename,
                mime="text/plain",
            )

        with tab2:
            if st.session_state.backtest_plot is not None:
                st.subheader("Performance Visualization")

                # Display the plot
                if st.session_state.backtest_plot.startswith("<div"):
                    # Matplotlib-based plot
                    st.markdown(st.session_state.backtest_plot, unsafe_allow_html=True)
                else:
                    # Backtesting library HTML plot
                    components.html(
                        st.session_state.backtest_plot,
                        height=600,
                        width=2000,
                        scrolling=True,
                    )

                st.info(
                    "💡 This plot shows your strategy's performance over time, including entry/exit points and portfolio value."
                )
            else:
                st.info(
                    "No plot available. The plot will be generated automatically after validation."
                )

        # with tab4:
        #     st.subheader("Strategy Version History")

        #     if st.session_state.strategy_versions:
        #         st.write(
        #             f"**Total versions saved:** {len(st.session_state.strategy_versions)}"
        #         )

        #         # Display versions in reverse order (newest first)
        #         for i, version in enumerate(
        #             reversed(st.session_state.strategy_versions)
        #         ):
        #             version_num = len(st.session_state.strategy_versions) - i

        #             with st.expander(
        #                 f"Version {version['version']} - {version.get('generation_mode', 'unknown')} ({version.get('timestamp', 'unknown')})"
        #             ):
        #                 col1, col2 = st.columns([3, 1])

        #                 with col1:
        #                     st.write(
        #                         f"**Strategy Idea:** {version.get('strategy_idea', 'N/A')}"
        #                     )
        #                     st.write(
        #                         f"**Generation Mode:** {version.get('generation_mode', 'N/A')}"
        #                     )
        #                     if version.get("base_version"):
        #                         st.write(
        #                             f"**Based on Version:** {version['base_version']}"
        #                         )
        #                     if version.get("correction_count", 0) > 0:
        #                         st.write(
        #                             f"**AI Corrections Applied:** {version['correction_count']}"
        #                         )

        #                     st.code(
        #                         (
        #                             version["code"][:500] + "..."
        #                             if len(version["code"]) > 500
        #                             else version["code"]
        #                         ),
        #                         language="python",
        #                     )

        #                 with col2:
        #                     if st.button(
        #                         f"Load v{version['version']}",
        #                         key=f"load_v{version['version']}",
        #                     ):
        #                         st.session_state.generated_code = version["code"]
        #                         st.session_state.current_strategy_idea = version[
        #                             "strategy_idea"
        #                         ]
        #                         st.success(f"Loaded version {version['version']}")
        #                         st.rerun()

        #                     if st.button(
        #                         f"Delete v{version['version']}",
        #                         key=f"delete_v{version['version']}",
        #                     ):
        #                         if delete_version_file(version):
        #                             # Refresh versions after deletion
        #                             st.session_state.strategy_versions = (
        #                                 load_versions_from_files()
        #                             )
        #                             st.success(
        #                                 f"Deleted version {version['version']} and file"
        #                             )
        #                             st.rerun()
        #                         else:
        #                             st.error("Failed to delete version file")

        #                     st.download_button(
        #                         f"Download v{version['version']}",
        #                         data=version["code"],
        #                         file_name=f"strategy_v{version['version']}.py",
        #                         mime="text/plain",
        #                         key=f"download_v{version['version']}",
        #                     )

        #         # Bulk actions
        #         st.subheader("Bulk Actions")
        #         col1, col2 = st.columns(2)

        #         with col1:
        #             if st.button("� Export Metadata"):
        #                 # Create metadata text file
        #                 metadata = "# Strategy Versions Metadata\n\n"
        #                 for version in st.session_state.strategy_versions:
        #                     metadata += f"Version {version['version']}:\n"
        #                     metadata += (
        #                         f"  - Mode: {version.get('generation_mode', 'N/A')}\n"
        #                     )
        #                     metadata += (
        #                         f"  - Timestamp: {version.get('timestamp', 'N/A')}\n"
        #                     )
        #                     metadata += f"  - Strategy Idea: {version.get('strategy_idea', 'N/A')}\n"
        #                     metadata += f"  - Corrections: {version.get('correction_count', 0)}\n\n"

        #                 timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        #                 metadata_filename = (
        #                     f"strategy_versions_metadata_{timestamp}.txt"
        #                 )
        #                 st.download_button(
        #                     "📥 Download Metadata",
        #                     data=metadata,
        #                     file_name=metadata_filename,
        #                     mime="text/plain",
        #                 )

        #         with col2:
        #             if st.button("🗑️ Clear All Versions", type="secondary"):
        #                 # Use session state for confirmation
        #                 if "confirm_clear" not in st.session_state:
        #                     st.session_state.confirm_clear = False

        #                 if not st.session_state.confirm_clear:
        #                     st.session_state.confirm_clear = True
        #                     st.warning(
        #                         "⚠️ Click again to confirm deletion of all versions!"
        #                     )
        #                     st.rerun()
        #                 else:
        #                     if clear_all_version_files():
        #                         st.session_state.strategy_versions = []
        #                         st.session_state.generated_code = ""
        #                         st.session_state.final_code = ""
        #                         st.session_state.confirm_clear = False
        #                         st.success("All versions and files cleared!")
        #                         st.rerun()
        #                     else:
        #                         st.error("Failed to clear version files")
        #     else:
        #         st.info(
        #             "No strategy versions saved yet. Generate or validate a strategy to start building your version history."
        #         )
        #         st.write(f"📁 Files will be saved to: `{VERSIONS_DIR}`")

        #     # Show directory info at bottom
        #     st.markdown("---")
        #     st.caption(f"📁 **Versions Directory:** `{VERSIONS_DIR.absolute()}`")
        #     version_files = list(VERSIONS_DIR.glob("*.py"))
        #     json_files = list(VERSIONS_DIR.glob("*.json"))
        #     st.caption(
        #         f"📄 **Files on disk:** {len(version_files)} Python files, {len(json_files)} metadata files"
        #     )

    # Display validation history
    if st.session_state.validation_history:
        with st.expander("Validation History"):
            for i, step in enumerate(st.session_state.validation_history, 1):
                st.write(f"{i}. {step}")


if __name__ == "__main__":
    main()
