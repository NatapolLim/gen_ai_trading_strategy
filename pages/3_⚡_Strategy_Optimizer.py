"""
Strategy Optimization Page for Collaborative AI Strategy Designer

This page allows users to optimize strategy parameters by running backtests
with different parameter combinations to find the best performing settings.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import json
import re
import ast
import inspect
from typing import Dict, Any, List, Tuple, Optional
import random
from itertools import product
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import time
import traceback
import os
import glob
import io
import matplotlib.pyplot as plt
import base64
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

START_EQUITY = 1_000_000

st.set_page_config(page_title="Strategy Optimizer", page_icon="⚡", layout="wide")

# ==========================================
# DATA HANDLING FUNCTIONS
# ==========================================


def get_available_data_files() -> List[Dict[str, Any]]:
    """Get list of available data files"""
    data_files = []
    data_dir = "market_data"

    if os.path.exists(data_dir):
        csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
        for file_path in csv_files:
            try:
                # Try to read file info
                df = pd.read_csv(file_path, nrows=1)
                file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB

                # Extract symbol and timeframe from filename
                filename = os.path.basename(file_path)
                parts = filename.replace(".csv", "").split("_")
                symbol = parts[0] if parts else "Unknown"
                timeframe = parts[1] if len(parts) > 1 else "Unknown"

                data_files.append(
                    {
                        "filepath": file_path,
                        "filename": filename,
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "size_mb": round(file_size, 2),
                        "rows": len(pd.read_csv(file_path)),
                    }
                )
            except Exception:
                continue

    return data_files


def load_data_from_file(filepath: str) -> Optional[pd.DataFrame]:
    """Load data from CSV file"""
    try:
        df = pd.read_csv(filepath)

        # Try to parse date column
        date_columns = ["Date", "Datetime", "date", "datetime", "timestamp"]
        for col in date_columns:
            if col in df.columns:
                df = df.copy()  # Make a copy before modifying
                df[col] = pd.to_datetime(df[col])
                df.set_index(col, inplace=True)
                break

        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None


def validate_data_for_backtesting(df: pd.DataFrame) -> bool:
    """Validate data has required columns for backtesting"""
    if df is None or df.empty:
        return False

    required_columns = ["Open", "High", "Low", "Close"]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")
        return False

    return True


def prepare_data_for_backtesting(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare data for backtesting"""
    if df is None:
        return df

    # Make a copy to avoid SettingWithCopyWarning
    df = df.copy()

    # Ensure columns are properly named
    column_mapping = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }

    # Rename columns if needed
    df = df.rename(columns=column_mapping)

    # Ensure numeric types
    numeric_columns = ["Open", "High", "Low", "Close"]
    if "Volume" in df.columns:
        numeric_columns.append("Volume")

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with NaN values in OHLC
    df = df.dropna(subset=["Open", "High", "Low", "Close"])

    return df


def create_mock_data() -> pd.DataFrame:
    """Create mock data for testing"""
    dates = pd.date_range(start="2023-01-01", end="2024-01-01", freq="D")
    np.random.seed(42)

    # Generate realistic OHLC data
    prices = []
    current_price = 100

    for _ in range(len(dates)):
        # Random walk with some volatility
        change = np.random.normal(0, 0.02)
        current_price *= 1 + change

        # Generate OHLC from the base price
        daily_vol = abs(np.random.normal(0, 0.01))
        high = current_price * (1 + daily_vol)
        low = current_price * (1 - daily_vol)
        open_price = current_price * (1 + np.random.normal(0, 0.005))
        close = current_price

        prices.append(
            {
                "Open": round(open_price, 2),
                "High": round(high, 2),
                "Low": round(low, 2),
                "Close": round(close, 2),
                "Volume": int(np.random.uniform(1000000, 5000000)),
            }
        )

    df = pd.DataFrame(prices, index=dates)
    return df


# Import necessary functions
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
    st.error("❌ Data loading functionality not available. Please check your setup.")

# Strategy versions directory
VERSIONS_DIR = Path("strategy_versions")


def run_optimized_backtest_and_plot(strategy_code, data_filepath, parameters):
    """Run backtest with optimized parameters and generate plot similar to Strategy Designer"""
    try:
        # Apply parameter replacements to the strategy code
        modified_code = strategy_code
        for param_name, param_value in parameters.items():
            patterns = [
                rf"(\s+{param_name}\s*=\s*)[0-9.]+(\s*#.*)?$",
                rf"(\s+{param_name}\s*:\s*\w+\s*=\s*)[0-9.]+(\s*#.*)?$",
                rf"({param_name}\s*=\s*)[0-9.]+(\s*[,)])?",
            ]
            
            for pattern in patterns:
                replacement = rf"\g<1>{param_value}\g<2>"
                new_code = re.sub(pattern, replacement, modified_code, flags=re.MULTILINE)
                if new_code != modified_code:
                    modified_code = new_code
                    break
        
        # Load and prepare data
        data = load_data_from_file(data_filepath)
        if data is None:
            return None, None, "Failed to load data"
        
        data = prepare_data_for_backtesting(data)
        
        # Create a temporary module to execute the strategy
        import tempfile
        import os
        import sys
        from importlib import import_module
        from importlib.util import spec_from_file_location, module_from_spec
        
        # Create temporary file with the strategy
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(modified_code)
            temp_strategy_path = f.name
        
        try:
            # Import the strategy module
            spec = spec_from_file_location("temp_strategy", temp_strategy_path)
            if spec is None or spec.loader is None:
                return None, None, "Could not create module spec"
                
            strategy_module = module_from_spec(spec)
            sys.modules["temp_strategy"] = strategy_module
            spec.loader.exec_module(strategy_module)
            
            # Get the strategy class
            strategy_class = getattr(strategy_module, 'MyStrategy', None)
            if strategy_class is None:
                # Try other common strategy class names
                for attr_name in dir(strategy_module):
                    attr = getattr(strategy_module, attr_name)
                    if hasattr(attr, '__bases__') and any('Strategy' in str(base) for base in attr.__bases__):
                        strategy_class = attr
                        break
            
            if strategy_class is None:
                return None, None, "No strategy class found in code"
            
            # Run the backtest
            from backtesting import Backtest
            bt = Backtest(data, strategy_class, cash=START_EQUITY, commission=.002)
            result = bt.run()
            
            # Convert result to dictionary
            stats = {}
            for key, value in result.items():
                try:
                    if pd.isna(value):
                        stats[key] = 'N/A'
                    elif isinstance(value, (int, float)):
                        stats[key] = float(value)
                    elif hasattr(value, 'total_seconds'):
                        stats[key] = str(value)
                    else:
                        stats[key] = str(value)
                except:
                    stats[key] = str(value)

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
                ax1.set_title(f"Strategy Backtest Results ") # - {data_source}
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
                    y=START_EQUITY, color="red", linestyle="--", alpha=0.7, label="Initial Capital"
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
            
            # Generate plot
            # try:
            #     # Try to get the Bokeh plot from backtesting library
            #     plot_obj = bt.plot(show_legend=True, superimpose=False, plot_volume=True, plot_pl=True)
                
            #     if plot_obj is not None:
            #         # Convert Bokeh plot to HTML
            #         from bokeh.embed import file_html
            #         from bokeh.resources import CDN
            #         plot_html = file_html(plot_obj, CDN, "Strategy Performance")
            #     else:
            #         # Fallback to matplotlib plot
            #         import matplotlib.pyplot as plt
            #         import io
            #         import base64
                    
            #         # Create a simple equity curve plot
            #         fig, ax = plt.subplots(figsize=(12, 6))
                    
            #         # Plot equity curve
            #         equity_curve = []
            #         cash = START_EQUITY
            #         shares = 0
                    
            #         for i, row in data.iterrows():
            #             portfolio_value = cash + shares * row['Close']
            #             equity_curve.append(portfolio_value)
                    
            #         ax.plot(data.index, equity_curve, label='Portfolio Value', linewidth=2)
            #         ax.set_title('Portfolio Performance', fontsize=14, fontweight='bold')
            #         ax.set_xlabel('Date')
            #         ax.set_ylabel('Portfolio Value ($)')
            #         ax.legend()
            #         ax.grid(True, alpha=0.3)
                    
            #         plt.tight_layout()
                    
            #         # Convert to base64
            #         img_buffer = io.BytesIO()
            #         plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
            #         img_buffer.seek(0)
            #         img_str = base64.b64encode(img_buffer.getvalue()).decode()
            #         plt.close()
                    
            #         plot_html = f'<div style="text-align: center;"><img src="data:image/png;base64,{img_str}" style="max-width: 100%; height: auto;"></div>'
                
            # except Exception as plot_error:
            #     st.warning(f"Could not generate plot: {plot_error}")
            #     plot_html = None
            
            # return stats, plot_html, None
            
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_strategy_path)
                if "temp_strategy" in sys.modules:
                    del sys.modules["temp_strategy"]
            except:
                pass
                
    except Exception as e:
        return None, None, str(e)


def save_optimized_strategy(version_info):
    """Save an optimized strategy version to file"""
    try:
        # Create safe filename with version number and sanitized strategy idea
        strategy_idea = version_info.get("strategy_idea", "unknown")
        
        # Create a safe, short filename
        # Remove all special characters and limit length
        safe_name = re.sub(r'[^\w\s-]', '', strategy_idea)  # Remove special chars
        safe_name = re.sub(r'[-\s]+', '_', safe_name)       # Replace spaces/hyphens with underscore
        safe_name = safe_name.strip('_')                     # Remove leading/trailing underscores
        safe_name = safe_name[:30]                           # Limit to 30 characters
        
        if not safe_name:
            safe_name = "strategy"
        
        # Create filename with safe components
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"v{version_info['version']:03d}_{safe_name}_{version_info.get('generation_mode', 'unknown')}_{timestamp}.py"
        filepath = VERSIONS_DIR / filename

        # Create header comment with metadata
        header = f'''"""
Strategy Version {version_info['version']}
Strategy Idea: {version_info.get('strategy_idea', 'N/A')}
Generation Mode: {version_info.get('generation_mode', 'N/A')}
Timestamp: {version_info.get('timestamp', 'N/A')}
Base Version: {version_info.get('base_version', 'N/A')}
Optimization Results: {version_info.get('optimization_results', 'N/A')}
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
        st.error(f"Error saving optimized strategy: {e}")
        return None


def load_strategy_versions():
    """Load all available strategy versions"""
    versions = []

    try:
        # Find all Python files in versions directory
        python_files = list(VERSIONS_DIR.glob("*.py"))

        for py_file in sorted(python_files):
            metadata_file = py_file.with_suffix(".json")

            if metadata_file.exists():
                # Load metadata from JSON
                try:
                    with open(metadata_file, "r", encoding="utf-8") as f:
                        version_info = json.load(f)

                    # Load code from Python file
                    with open(py_file, "r", encoding="utf-8") as f:
                        content = f.read()
                        
                    # Extract code after the header comment
                    # Look for the end of the first docstring (header metadata)
                    if content.startswith('"""'):
                        # Find the end of the first docstring
                        first_quote_end = content.find('"""', 3)
                        if first_quote_end != -1:
                            # Extract everything after the first docstring
                            version_info["code"] = content[first_quote_end + 3:].strip()
                        else:
                            # Fallback: use entire content if parsing fails
                            version_info["code"] = content
                    else:
                        # No header docstring, use entire content
                        version_info["code"] = content

                    version_info["file_path"] = str(py_file)
                    versions.append(version_info)
                except Exception as e:
                    st.warning(f"Error loading version from {py_file}: {e}")

    except Exception as e:
        st.error(f"Error loading strategy versions: {e}")

    return sorted(versions, key=lambda x: x.get("version", 0), reverse=True)


def extract_strategy_parameters(code: str) -> Dict[str, Dict[str, Any]]:
    """Extract tunable parameters from strategy code"""
    parameters = {}

    try:
        # First, try to extract only the actual Python code if it's mixed with documentation
        # Look for imports and class definitions to identify the start of Python code
        lines = code.split('\n')
        python_start = 0
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            if (stripped.startswith('import ') or 
                stripped.startswith('from ') or 
                stripped.startswith('class ') or
                stripped.startswith('def ')):
                python_start = i
                break
        
        # If we found Python code, extract from that point
        if python_start > 0:
            code = '\n'.join(lines[python_start:])
        
        # Parse the code to extract class variables
        tree = ast.parse(code)

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                # Look for class variables with type annotations and simple assignments
                for item in node.body:
                    param_name = None
                    param_type = "unknown"
                    default_value = None

                    # Handle type annotated assignments (e.g., period: int = 20)
                    if isinstance(item, ast.AnnAssign) and isinstance(
                        item.target, ast.Name
                    ):
                        param_name = item.target.id

                        # Get the type annotation
                        if isinstance(item.annotation, ast.Name):
                            param_type = item.annotation.id

                        # Get the default value
                        if item.value:
                            if isinstance(item.value, ast.Constant):
                                default_value = item.value.value
                            elif isinstance(
                                item.value, ast.Num
                            ):  # For older Python versions
                                default_value = item.value.n

                    # Handle simple assignments (e.g., period = 20)
                    elif isinstance(item, ast.Assign):
                        if len(item.targets) == 1 and isinstance(
                            item.targets[0], ast.Name
                        ):
                            param_name = item.targets[0].id

                            # Get the default value and infer type
                            if isinstance(item.value, ast.Constant):
                                default_value = item.value.value
                                param_type = type(default_value).__name__
                            elif isinstance(
                                item.value, ast.Num
                            ):  # For older Python versions
                                default_value = item.value.n
                                param_type = (
                                    "int" if isinstance(default_value, int) else "float"
                                )

                    # Process the parameter if we found one
                    if param_name and default_value is not None:
                        # Skip if it's not a tunable parameter (based on common patterns)
                        if param_name.startswith("_") or param_name in [
                            "data",
                            "equity",
                            "position",
                        ]:
                            continue

                        # Only include numeric parameters
                        if not isinstance(default_value, (int, float)):
                            continue

                        # Determine parameter info based on type and value
                        param_info = {
                            "type": param_type,
                            "default": default_value,
                            "current": default_value,
                        }

                        # Set reasonable ranges based on parameter type and name
                        if param_type in ["int", "integer"] or isinstance(
                            default_value, int
                        ):
                            if "period" in param_name.lower():
                                param_info.update({"min": 5, "max": 100, "step": 1})
                            elif "level" in param_name.lower():
                                param_info.update({"min": 10, "max": 90, "step": 5})
                            else:
                                param_info.update(
                                    {
                                        "min": max(1, int(default_value * 0.5)),
                                        "max": int(default_value * 2),
                                        "step": 1,
                                    }
                                )

                        elif param_type in ["float", "double"] or isinstance(
                            default_value, float
                        ):
                            if (
                                "risk" in param_name.lower()
                                or "percent" in param_name.lower()
                            ):
                                param_info.update(
                                    {"min": 0.001, "max": 0.1, "step": 0.001}
                                )
                            elif "threshold" in param_name.lower():
                                param_info.update({"min": 0.1, "max": 5.0, "step": 0.1})
                            else:
                                min_val = (
                                    max(0.001, default_value * 0.1)
                                    if default_value > 0
                                    else 0.001
                                )
                                max_val = (
                                    default_value * 3.0 if default_value > 0 else 1.0
                                )
                                param_info.update(
                                    {"min": min_val, "max": max_val, "step": min_val}
                                )

                        parameters[param_name] = param_info

    except Exception as e:
        st.warning(f"Error extracting parameters with AST: {e}")
        # Fallback: try simple regex-based extraction from class definitions
        try:
            # Find strategy class definitions
            class_pattern = r'class\s+\w+.*?:'
            lines = code.split("\n")
            in_class = False
            
            for line_num, line in enumerate(lines):
                stripped_line = line.strip()
                
                # Check if we're entering a class definition
                if re.match(class_pattern, stripped_line):
                    in_class = True
                    continue
                
                # Check if we're exiting the class (new class or function at same level)
                if in_class and stripped_line and not line.startswith(' ') and not line.startswith('\t'):
                    if stripped_line.startswith(('class ', 'def ', 'import ', 'from ')):
                        in_class = False
                        continue
                
                # Look for parameter assignments within the class
                if (in_class and "=" in stripped_line and 
                    not stripped_line.startswith("#") and 
                    not stripped_line.startswith("def") and
                    not stripped_line.startswith("class") and
                    not "self." in stripped_line):
                    
                    parts = stripped_line.split("=", 1)
                    if len(parts) == 2:
                        param_name = parts[0].strip()
                        value_part = parts[1].strip()

                        # Remove comments
                        if "#" in value_part:
                            value_part = value_part.split("#")[0].strip()

                        # Try to parse as number
                        try:
                            if "." in value_part:
                                default_value = float(value_part)
                                param_type = "float"
                            else:
                                default_value = int(value_part)
                                param_type = "int"

                            # Skip common non-parameter variables
                            if param_name.startswith("_") or param_name in [
                                "data", "equity", "position", "self"
                            ]:
                                continue

                            param_info = {
                                "type": param_type,
                                "default": default_value,
                                "current": default_value,
                            }

                            # Set default ranges
                            if param_type == "int":
                                param_info.update({
                                    "min": max(1, int(default_value * 0.5)),
                                    "max": int(default_value * 2),
                                    "step": 1,
                                })
                            else:  # float
                                min_val = max(0.001, default_value * 0.1) if default_value > 0 else 0.001
                                max_val = default_value * 3.0 if default_value > 0 else 1.0
                                param_info.update({
                                    "min": min_val,
                                    "max": max_val,
                                    "step": min_val,
                                })

                            parameters[param_name] = param_info

                        except ValueError:
                            continue  # Skip non-numeric values
                            
        except Exception as fallback_error:
            st.error(f"Both parameter extraction methods failed. AST error: {e}. Fallback error: {fallback_error}")
            st.info("💡 Make sure your strategy file contains a valid Python class with numeric parameters.")

    return parameters


def generate_parameter_combinations(
    param_ranges: Dict[str, Dict], num_trials: int
) -> List[Dict[str, Any]]:
    """Generate parameter combinations for optimization"""
    combinations = []

    if not param_ranges:
        return combinations

    # Generate random combinations
    for _ in range(num_trials):
        combination = {}

        for param_name, param_info in param_ranges.items():
            param_type = param_info.get("type", "int")
            min_val = param_info.get("min", 1)
            max_val = param_info.get("max", 10)
            step = param_info.get("step", 1)

            if param_type == "int":
                # Generate random integer within range
                value = random.randint(min_val, max_val)
                # Round to nearest step
                value = round(value / step) * step
                combination[param_name] = int(value)

            elif param_type == "float":
                # Generate random float within range
                value = random.uniform(min_val, max_val)
                # Round to step precision
                value = round(value / step) * step
                combination[param_name] = round(value, 6)

        combinations.append(combination)

    return combinations


def run_strategy_backtest(
    code: str, parameters: Dict[str, Any], data: pd.DataFrame
) -> Tuple[Optional[object], Optional[str]]:
    """Run backtest with specific parameters"""
    try:
        # Create modified code with new parameters
        modified_code = code

        # Replace parameter values in the code using multiple patterns
        for param_name, param_value in parameters.items():
            original_code = modified_code

            # Pattern 1: class variable assignments (most common)
            pattern1 = rf"(\s+{param_name}\s*=\s*)[0-9.]+(\s*#.*)?$"
            replacement1 = rf"\g<1>{param_value}\g<2>"
            modified_code = re.sub(
                pattern1, replacement1, modified_code, flags=re.MULTILINE
            )

            # Pattern 2: type annotated assignments
            pattern2 = rf"(\s+{param_name}\s*:\s*\w+\s*=\s*)[0-9.]+(\s*#.*)?$"
            replacement2 = rf"\g<1>{param_value}\g<2>"
            modified_code = re.sub(
                pattern2, replacement2, modified_code, flags=re.MULTILINE
            )

            # Pattern 3: constructor parameters
            pattern3 = rf"({param_name}\s*=\s*)[0-9.]+(\s*[,)])?"
            replacement3 = rf"\g<1>{param_value}\g<2>"
            modified_code = re.sub(
                pattern3, replacement3, modified_code, flags=re.MULTILINE
            )

            # Check if any replacement was made
            if modified_code == original_code:
                # Try a more relaxed pattern
                pattern4 = rf"({param_name}\s*=\s*)[0-9.-]+([^0-9.]|$)"
                replacement4 = rf"\g<1>{param_value}\g<2>"
                modified_code = re.sub(pattern4, replacement4, modified_code)

                if modified_code == original_code:
                    # Last resort - simple replace
                    if f"{param_name} = " in modified_code:
                        lines = modified_code.split("\n")
                        for i, line in enumerate(lines):
                            if f"{param_name} = " in line and any(
                                c.isdigit() for c in line
                            ):
                                # Find the number and replace it
                                lines[i] = re.sub(
                                    rf"({param_name}\s*=\s*)[0-9.-]+",
                                    rf"\g<1>{param_value}",
                                    line,
                                )
                                break
                        modified_code = "\n".join(lines)

        # Add required imports to the code
        imports_code = """
import pandas as pd
import numpy as np
from backtesting import Strategy
import talib

"""

        # Combine imports with modified code
        full_code = imports_code + modified_code

        # Execute the modified code
        exec_globals = {
            "pd": pd,
            "np": np,
            "__builtins__": __builtins__,
            "Strategy": None,  # Will be imported
        }

        # Import backtesting first
        try:
            from backtesting import Strategy, Backtest

            exec_globals["Strategy"] = Strategy
            exec_globals["Backtest"] = Backtest
        except ImportError as ie:
            return None, f"Missing backtesting library: {ie}"

        # Try to import talib (optional)
        try:
            import talib

            exec_globals["talib"] = talib
        except ImportError:
            pass  # talib is optional

        exec(full_code, exec_globals)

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
            return None, "No Strategy class found in code"

        # Validate data
        if data is None or data.empty:
            return None, "No data provided for backtesting"

        # Ensure data has required OHLCV columns
        required_cols = ["Open", "High", "Low", "Close"]
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            return None, f"Missing required columns in data: {missing_cols}"

        # Run backtest
        bt = Backtest(data, strategy_class, cash=START_EQUITY, commission=0.002, finalize_trades=True)
        stats = bt.run()

        return stats, None

    except Exception as e:
        # Provide more detailed error information
        import traceback

        error_details = f"Error: {str(e)}\nTraceback: {traceback.format_exc()}"
        return None, error_details


def optimize_strategy(
    code: str,
    data: pd.DataFrame,
    param_ranges: Dict,
    num_trials: int,
    optimization_metric: str = "Return [%]",
    sampler_type: str = "TPE (Tree Parzen Estimator)",
    n_startup_trials: int = 10,
    use_pruning: bool = True,
    pruner_patience: int = 5,
) -> List[Dict]:
    """Run strategy optimization using Optuna"""
    results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Create a placeholder for optimization metrics display
    metrics_placeholder = st.empty()
    
    # Optuna study configuration
    study_name = f"strategy_optimization_{int(time.time())}"
    
    # Configure the optimization direction based on metric
    if optimization_metric in ["Max Drawdown [%]"]:
        direction = "minimize"  # Lower drawdown is better
    else:
        direction = "maximize"  # Higher return, Sharpe ratio, win rate is better
    
    # Configure sampler based on selection
    if sampler_type == "TPE (Tree Parzen Estimator)":
        sampler = TPESampler(seed=42, n_startup_trials=n_startup_trials)
    elif sampler_type == "Random":
        sampler = optuna.samplers.RandomSampler(seed=42)
    elif sampler_type == "CMA-ES":
        sampler = optuna.samplers.CmaEsSampler(seed=42, n_startup_trials=n_startup_trials)
    else:
        sampler = TPESampler(seed=42, n_startup_trials=n_startup_trials)
    
    # Configure pruner
    if use_pruning:
        pruner = MedianPruner(n_startup_trials=pruner_patience, n_warmup_steps=pruner_patience)
    else:
        pruner = optuna.pruners.NopPruner()
    
    # Create Optuna study with configured sampler and pruner
    study = optuna.create_study(
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        study_name=study_name
    )
    
    # Track the best result so far
    best_result = {"value": float('-inf') if direction == "maximize" else float('inf')}
    trial_count = 0
    successful_trials = 0
    pruned_trials = 0
    
    def objective(trial):
        nonlocal trial_count, successful_trials, best_result, pruned_trials
        
        trial_count += 1
        
        # Update progress
        progress_bar.progress(min(trial_count / num_trials, 1.0))
        status_text.text(
            f"Running Optuna trial {trial_count}/{num_trials}... (Success: {successful_trials}, Pruned: {pruned_trials})"
        )
        
        # Generate parameters using Optuna's suggestion methods
        params = {}
        for param_name, param_info in param_ranges.items():
            param_type = param_info.get("type", "int")
            min_val = param_info.get("min", 1)
            max_val = param_info.get("max", 10)
            step = param_info.get("step", 1)
            
            if param_type == "int":
                params[param_name] = trial.suggest_int(
                    param_name, 
                    min_val, 
                    max_val,
                    step=step
                )
            elif param_type == "float":
                params[param_name] = trial.suggest_float(
                    param_name, 
                    min_val, 
                    max_val,
                    step=step
                )
        
        # Run backtest with these parameters
        stats, error = run_strategy_backtest(code, params, data)
        
        if stats is not None and error is None:
            successful_trials += 1
            
            # Parse statistics safely
            try:
                stats_str = str(stats)
                
                # Parse return percentage
                return_match = re.search(r"Return \[%\]\s+([0-9.-]+)", stats_str)
                return_pct = float(return_match.group(1)) if return_match else 0
                
                # Parse Sharpe ratio
                sharpe_match = re.search(r"Sharpe Ratio\s+([0-9.-]+)", stats_str)
                sharpe_ratio = float(sharpe_match.group(1)) if sharpe_match else 0
                
                # Parse Max Drawdown
                drawdown_match = re.search(r"Max\. Drawdown \[%\]\s+([0-9.-]+)", stats_str)
                max_drawdown = float(drawdown_match.group(1)) if drawdown_match else 0
                
                # Parse number of trades
                trades_match = re.search(r"# Trades\s+([0-9]+)", stats_str)
                total_trades = int(trades_match.group(1)) if trades_match else 0
                
                # Parse win rate
                winrate_match = re.search(r"Win Rate \[%\]\s+([0-9.-]+)", stats_str)
                win_rate = float(winrate_match.group(1)) if winrate_match else 0
                
            except Exception:
                return_pct = sharpe_ratio = max_drawdown = total_trades = win_rate = 0
            
            # Store the result
            result = {
                "trial": trial_count,
                "parameters": params.copy(),
                "return_pct": return_pct,
                "sharpe_ratio": sharpe_ratio,
                "max_drawdown": max_drawdown,
                "total_trades": total_trades,
                "win_rate": win_rate,
                "stats": stats,
                "pruned": False,
            }
            results.append(result)
            
            # Report intermediate values for pruning (if enabled)
            if use_pruning and trial_count > pruner_patience:
                # Use a simple intermediate metric for pruning decisions
                intermediate_value = {
                    "Return [%]": return_pct,
                    "Sharpe Ratio": sharpe_ratio,
                    "Win Rate [%]": win_rate,
                    "Max Drawdown [%]": abs(max_drawdown),
                }.get(optimization_metric, return_pct)
                
                trial.report(intermediate_value, trial_count)
                
                # Check if trial should be pruned
                if trial.should_prune():
                    pruned_trials += 1
                    # Add pruned trial to results
                    result["pruned"] = True
                    raise optuna.TrialPruned()
            
            # Update best result tracking
            metric_value = {
                "Return [%]": return_pct,
                "Sharpe Ratio": sharpe_ratio,
                "Win Rate [%]": win_rate,
                "Max Drawdown [%]": abs(max_drawdown),
            }.get(optimization_metric, return_pct)
            
            is_better = (
                (direction == "maximize" and metric_value > best_result["value"]) or
                (direction == "minimize" and metric_value < best_result["value"])
            )
            
            if is_better:
                best_result = {
                    "value": metric_value,
                    "trial": trial_count,
                    "params": params.copy(),
                    "return": return_pct,
                    "sharpe": sharpe_ratio,
                    "drawdown": max_drawdown,
                }
                
                # Display current best result
                with metrics_placeholder.container():
                    st.success(f"🎯 **New Best Result Found!** (Trial {trial_count})")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Return", f"{return_pct:.2f}%")
                    with col2:
                        st.metric("Sharpe Ratio", f"{sharpe_ratio:.3f}")
                    with col3:
                        st.metric("Win Rate", f"{win_rate:.1f}%")
                    with col4:
                        st.metric("Max Drawdown", f"{abs(max_drawdown):.2f}%")
                    
                    st.write("**Optimal Parameters:**")
                    param_cols = st.columns(min(len(params), 4))
                    for i, (param_name, param_value) in enumerate(params.items()):
                        with param_cols[i % len(param_cols)]:
                            st.write(f"**{param_name}:** {param_value}")
            
            # Return the metric value for Optuna to optimize
            return metric_value
        
        else:
            # Handle failed trials
            result = {
                "trial": trial_count,
                "parameters": params.copy(),
                "error": error,
                "return_pct": -999,
                "sharpe_ratio": -999,
                "max_drawdown": 999,
                "total_trades": 0,
                "win_rate": 0,
                "pruned": False,
            }
            results.append(result)
            
            # For failed trials, return a penalty value
            if direction == "maximize":
                return float('-inf')
            else:
                return float('inf')
    
    # Run the Optuna optimization
    try:
        with st.expander("🔬 **Optuna Optimization Progress**", expanded=False):
            st.write(f"**Optimization Target:** {optimization_metric} ({direction})")
            st.write(f"**Sampler:** {sampler_type}")
            st.write(f"**Pruner:** {'Enabled' if use_pruning else 'Disabled'}")
            
            # Show sample parameters for the first few trials
            if trial_count < 3:
                st.write("**Parameter Ranges:**")
                for param_name, param_info in param_ranges.items():
                    st.write(f"- **{param_name}**: {param_info['min']} to {param_info['max']} (type: {param_info['type']})")
        
        # Run the optimization
        study.optimize(objective, n_trials=num_trials, show_progress_bar=False)
        
        # Final status update
        progress_bar.progress(1.0)
        success_rate = successful_trials / num_trials * 100 if num_trials > 0 else 0
        status_text.text(
            f"✅ Optuna optimization completed! Success: {successful_trials}/{num_trials} ({success_rate:.1f}%), Pruned: {pruned_trials}"
        )
        
        # Display optimization summary
        if successful_trials > 0:
            st.success(f"🎉 **Optimization Complete!**")
            
            with st.expander("📈 **Optuna Study Summary**", expanded=True):
                st.write(f"**Best {optimization_metric}:** {study.best_value:.4f}")
                st.write(f"**Best Trial:** {study.best_trial.number}")
                st.write(f"**Total Trials:** {len(study.trials)}")
                st.write(f"**Successful Trials:** {successful_trials}")
                st.write(f"**Pruned Trials:** {pruned_trials}")
                
                st.write("**Best Parameters:**")
                best_params_cols = st.columns(min(len(study.best_params), 4))
                for i, (param_name, param_value) in enumerate(study.best_params.items()):
                    with best_params_cols[i % len(best_params_cols)]:
                        st.metric(param_name, param_value)
                
                # Show parameter importance if enough trials
                if successful_trials >= 10:
                    try:
                        param_importance = optuna.importance.get_param_importances(study)
                        st.write("**Parameter Importance:**")
                        importance_data = []
                        for param, importance in param_importance.items():
                            importance_data.append({"Parameter": param, "Importance": f"{importance:.3f}"})
                        st.dataframe(pd.DataFrame(importance_data), hide_index=True)
                    except Exception:
                        pass  # Skip if importance calculation fails
                
                # Store study in session state for further analysis
                st.session_state.optuna_study = study
        
    except Exception as e:
        st.error(f"❌ Optuna optimization failed: {e}")
        progress_bar.progress(1.0)
        status_text.text(f"Optimization failed after {trial_count} trials")
    
    return results


def create_optimization_results_chart(results: List[Dict], metric: str) -> go.Figure:
    """Create comprehensive visualization of optimization results"""
    if not results:
        return go.Figure()

    # Filter successful results
    successful_results = [r for r in results if r.get("return_pct", -999) > -999]

    if not successful_results:
        fig = go.Figure()
        fig.add_annotation(
            text="No successful optimization trials to display",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            xanchor="center",
            yanchor="middle",
            showarrow=False,
            font=dict(size=16, color="red"),
        )
        return fig

    # Extract data for plotting
    trials = [r["trial"] for r in successful_results]

    # Get the metric values with proper key mapping
    metric_key_map = {
        "Return [%]": "return_pct",
        "Sharpe Ratio": "sharpe_ratio",
        "Win Rate [%]": "win_rate",
        "Max Drawdown [%]": "max_drawdown",
    }

    metric_key = metric_key_map.get(
        metric,
        metric.lower().replace(" ", "_").replace("[%]", "_pct").replace(".", "_"),
    )
    values = [r.get(metric_key, 0) for r in successful_results]

    # Get additional metrics for color coding and sizing
    returns = [r.get("return_pct", 0) for r in successful_results]
    sharpe_ratios = [r.get("sharpe_ratio", 0) for r in successful_results]
    drawdowns = [abs(r.get("max_drawdown", 0)) for r in successful_results]
    trade_counts = [r.get("total_trades", 0) for r in successful_results]

    # Create subplots with multiple views
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            f"{metric} vs Trial Number",
            "Return vs Sharpe Ratio",
            "Parameter Performance Heatmap",
            "Risk vs Return Analysis",
        ),
        specs=[
            [{"secondary_y": False}, {"secondary_y": False}],
            [{"secondary_y": False}, {"secondary_y": False}],
        ],
    )

    # 1. Main metric vs trial number (top-left)
    # Color based on performance ranking
    max_val = max(values) if values else 1
    min_val = min(values) if values else 0
    range_val = max_val - min_val if max_val != min_val else 1

    # Normalize values for color mapping (0-1)
    if metric == "Max Drawdown [%]":
        # For drawdown, lower is better (invert colors)
        normalized_colors = [(max_val - v) / range_val for v in values]
        colorscale = "RdYlGn"  # Red (bad) to Green (good)
    else:
        # For other metrics, higher is better
        normalized_colors = [(v - min_val) / range_val for v in values]
        colorscale = "Viridis"  # Purple (low) to Yellow (high)

    fig.add_trace(
        go.Scatter(
            x=trials,
            y=values,
            mode="markers+lines",
            marker=dict(
                size=[
                    8 + (tc / 10) for tc in trade_counts
                ],  # Size based on trade count
                color=normalized_colors,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(
                    title=f"{metric}<br>Performance", x=0.48, y=0.8, len=0.35
                ),
                line=dict(width=1, color="white"),
            ),
            line=dict(width=1, color="rgba(128,128,128,0.3)"),
            text=[
                f"Trial {t}<br>{metric}: {v:.2f}<br>Trades: {tc}"
                for t, v, tc in zip(trials, values, trade_counts)
            ],
            hovertemplate="%{text}<extra></extra>",
            name=metric,
        ),
        row=1,
        col=1,
    )

    # 2. Return vs Sharpe Ratio scatter (top-right)
    fig.add_trace(
        go.Scatter(
            x=sharpe_ratios,
            y=returns,
            mode="markers",
            marker=dict(
                size=[
                    6 + min(dd / 5, 20) for dd in drawdowns
                ],  # Size based on drawdown
                color=normalized_colors,
                colorscale="RdYlBu",  # Red (bad) to Blue (good)
                showscale=False,
                line=dict(width=1, color="white"),
                opacity=0.8,
            ),
            text=[
                f"Trial {t}<br>Return: {r:.1f}%<br>Sharpe: {s:.2f}<br>Drawdown: {d:.1f}%"
                for t, r, s, d in zip(trials, returns, sharpe_ratios, drawdowns)
            ],
            hovertemplate="%{text}<extra></extra>",
            name="Risk-Return Profile",
        ),
        row=1,
        col=2,
    )

    # 3. Top 10 performance bars (bottom-left)
    # Get top 10 results
    if metric == "Max Drawdown [%]":
        top_indices = sorted(range(len(values)), key=lambda i: values[i])[:10]
    else:
        top_indices = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[
            :10
        ]

    top_trials = [trials[i] for i in top_indices]
    top_values = [values[i] for i in top_indices]

    # Create distinct colors for top 10
    colors = [
        "#2E8B57",
        "#4169E1",
        "#FF6347",
        "#32CD32",
        "#FF1493",
        "#00CED1",
        "#FF8C00",
        "#9370DB",
        "#20B2AA",
        "#DC143C",
    ]

    fig.add_trace(
        go.Bar(
            x=[f"T{t}" for t in top_trials],
            y=top_values,
            marker=dict(
                color=colors[: len(top_values)], line=dict(width=1, color="white")
            ),
            text=[f"{v:.2f}" for v in top_values],
            textposition="auto",
            name="Top 10 Trials",
        ),
        row=2,
        col=1,
    )

    # 4. Risk vs Return analysis (bottom-right)
    # Create efficiency frontier style plot

    # Calculate risk-adjusted return (simple version)
    risk_adjusted = []
    for i in range(len(successful_results)):
        if drawdowns[i] > 0:
            risk_adj = returns[i] / drawdowns[i]  # Return per unit of risk
        else:
            risk_adj = returns[i]
        risk_adjusted.append(risk_adj)

    fig.add_trace(
        go.Scatter(
            x=drawdowns,
            y=returns,
            mode="markers",
            marker=dict(
                size=10,
                color=risk_adjusted,
                colorscale="Plasma",  # Purple to Yellow
                showscale=True,
                colorbar=dict(title="Risk-Adjusted<br>Return", x=1.02, y=0.2, len=0.35),
                line=dict(width=1, color="white"),
            ),
            text=[
                f"Trial {t}<br>Return: {r:.1f}%<br>Risk: {d:.1f}%<br>Risk-Adj: {ra:.2f}"
                for t, r, d, ra in zip(trials, returns, drawdowns, risk_adjusted)
            ],
            hovertemplate="%{text}<extra></extra>",
            name="Risk Analysis",
        ),
        row=2,
        col=2,
    )

    # Update layout for each subplot
    fig.update_xaxes(title_text="Trial Number", row=1, col=1)
    fig.update_yaxes(title_text=metric, row=1, col=1)

    fig.update_xaxes(title_text="Sharpe Ratio", row=1, col=2)
    fig.update_yaxes(title_text="Return [%]", row=1, col=2)

    fig.update_xaxes(title_text="Top Trials", row=2, col=1)
    fig.update_yaxes(title_text=metric, row=2, col=1)

    fig.update_xaxes(title_text="Max Drawdown [%]", row=2, col=2)
    fig.update_yaxes(title_text="Return [%]", row=2, col=2)

    # Update overall layout
    fig.update_layout(
        title={
            "text": f"Comprehensive Optimization Analysis - {metric}",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 16},
        },
        height=700,
        showlegend=False,
        plot_bgcolor="rgba(245,245,245,0.8)",
        paper_bgcolor="white",
        font=dict(size=10),
    )

    return fig


def create_optuna_advanced_charts() -> None:
    """Create advanced Optuna-specific visualizations if study is available"""
    if 'optuna_study' not in st.session_state:
        return
    
    study = st.session_state.optuna_study
    
    try:
        st.subheader("🔬 Advanced Optuna Analysis")
        
        # Create three columns for different visualizations
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            st.write("**📈 Optimization History**")
            
            # Get trial values over time
            trial_numbers = [trial.number for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
            trial_values = [trial.value for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
            
            if trial_numbers and trial_values:
                # Create optimization history plot
                fig_history = go.Figure()
                
                # Plot all trial values
                fig_history.add_trace(go.Scatter(
                    x=trial_numbers,
                    y=trial_values,
                    mode='markers',
                    name='Trial Values',
                    marker=dict(size=6, color='lightblue', opacity=0.6),
                    text=[f"Trial {n}: {v:.4f}" for n, v in zip(trial_numbers, trial_values)],
                    hovertemplate="%{text}<extra></extra>"
                ))
                
                # Plot best value so far
                best_values = []
                current_best = float('-inf') if study.direction == optuna.study.StudyDirection.MAXIMIZE else float('inf')
                
                for value in trial_values:
                    if study.direction == optuna.study.StudyDirection.MAXIMIZE:
                        current_best = max(current_best, value)
                    else:
                        current_best = min(current_best, value)
                    best_values.append(current_best)
                
                fig_history.add_trace(go.Scatter(
                    x=trial_numbers,
                    y=best_values,
                    mode='lines',
                    name='Best Value So Far',
                    line=dict(color='red', width=3),
                    text=[f"Best so far: {v:.4f}" for v in best_values],
                    hovertemplate="%{text}<extra></extra>"
                ))
                
                fig_history.update_layout(
                    title="Optimization Progress Over Time",
                    xaxis_title="Trial Number",
                    yaxis_title="Objective Value",
                    height=400,
                    showlegend=True
                )
                
                st.plotly_chart(fig_history, use_container_width=True)
            
        with viz_col2:
            st.write("**🎯 Parameter Relationships**")
            
            if len(study.best_params) >= 2:
                # Create parameter correlation plot
                param_names = list(study.best_params.keys())
                
                if len(param_names) >= 2:
                    param1, param2 = param_names[0], param_names[1]
                    
                    # Get parameter values and objective values for all completed trials
                    param1_values = []
                    param2_values = []
                    objective_values = []
                    
                    for trial in study.trials:
                        if trial.state == optuna.trial.TrialState.COMPLETE:
                            if param1 in trial.params and param2 in trial.params:
                                param1_values.append(trial.params[param1])
                                param2_values.append(trial.params[param2])
                                objective_values.append(trial.value)
                    
                    if param1_values and param2_values:
                        fig_param = go.Figure()
                        
                        fig_param.add_trace(go.Scatter(
                            x=param1_values,
                            y=param2_values,
                            mode='markers',
                            marker=dict(
                                size=8,
                                color=objective_values,
                                colorscale='Viridis',
                                showscale=True,
                                colorbar=dict(title="Objective<br>Value"),
                                line=dict(width=1, color='white')
                            ),
                            text=[f"{param1}: {p1}<br>{param2}: {p2}<br>Value: {v:.4f}" 
                                  for p1, p2, v in zip(param1_values, param2_values, objective_values)],
                            hovertemplate="%{text}<extra></extra>",
                            name="Trials"
                        ))
                        
                        # Highlight best trial
                        best_trial = study.best_trial
                        if param1 in best_trial.params and param2 in best_trial.params:
                            fig_param.add_trace(go.Scatter(
                                x=[best_trial.params[param1]],
                                y=[best_trial.params[param2]],
                                mode='markers',
                                marker=dict(size=15, color='red', symbol='star'),
                                name='Best Trial',
                                text=[f"Best: {param1}={best_trial.params[param1]}, {param2}={best_trial.params[param2]}"],
                                hovertemplate="%{text}<extra></extra>"
                            ))
                        
                        fig_param.update_layout(
                            title=f"Parameter Space: {param1} vs {param2}",
                            xaxis_title=param1,
                            yaxis_title=param2,
                            height=400,
                            showlegend=True
                        )
                        
                        st.plotly_chart(fig_param, use_container_width=True)
                    else:
                        st.info("Not enough data for parameter relationship plot")
                else:
                    st.info("Need at least 2 parameters for relationship plot")
            else:
                st.info("Not enough parameters for relationship analysis")
        
        # Full-width parameter importance plot
        st.write("**📊 Parameter Importance Analysis**")
        
        try:
            param_importance = optuna.importance.get_param_importances(study)
            
            if param_importance:
                # Create parameter importance bar chart
                params = list(param_importance.keys())
                importances = list(param_importance.values())
                
                fig_importance = go.Figure()
                fig_importance.add_trace(go.Bar(
                    x=params,
                    y=importances,
                    marker=dict(
                        color=importances,
                        colorscale='RdYlBu',
                        showscale=True,
                        colorbar=dict(title="Importance")
                    ),
                    text=[f"{imp:.3f}" for imp in importances],
                    textposition='auto',
                    name='Parameter Importance'
                ))
                
                fig_importance.update_layout(
                    title="Parameter Importance (Higher = More Impact on Objective)",
                    xaxis_title="Parameters",
                    yaxis_title="Importance Score",
                    height=400,
                    showlegend=False
                )
                
                st.plotly_chart(fig_importance, use_container_width=True)
                
                # Add interpretation
                most_important = max(param_importance.items(), key=lambda x: x[1])
                least_important = min(param_importance.items(), key=lambda x: x[1])
                
                st.info(f"""
                📈 **Key Insights:**
                - Most important parameter: **{most_important[0]}** (importance: {most_important[1]:.3f})
                - Least important parameter: **{least_important[0]}** (importance: {least_important[1]:.3f})
                - Focus optimization efforts on the most important parameters for better results
                """)
            else:
                st.warning("Could not calculate parameter importance - need more successful trials")
                
        except Exception as e:
            st.warning(f"Parameter importance analysis failed: {e}")
        
        # Study statistics
        with st.expander("📋 **Detailed Study Statistics**", expanded=False):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Completed Trials", len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]))
                st.metric("Failed Trials", len([t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]))
            
            with col2:
                st.metric("Pruned Trials", len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]))
                st.metric("Best Trial Number", study.best_trial.number)
            
            with col3:
                st.metric("Best Value", f"{study.best_value:.6f}")
                direction_text = "Maximize" if study.direction == optuna.study.StudyDirection.MAXIMIZE else "Minimize"
                st.metric("Direction", direction_text)
            
            # Show all trials summary
            st.write("**All Trials Summary:**")
            trials_data = []
            for trial in study.trials[-10:]:  # Show last 10 trials
                state_emoji = {
                    optuna.trial.TrialState.COMPLETE: "✅",
                    optuna.trial.TrialState.FAIL: "❌", 
                    optuna.trial.TrialState.PRUNED: "✂️",
                    optuna.trial.TrialState.RUNNING: "🏃"
                }.get(trial.state, "❓")
                
                trials_data.append({
                    "Trial": trial.number,
                    "State": f"{state_emoji} {trial.state.name}",
                    "Value": f"{trial.value:.4f}" if trial.value is not None else "N/A",
                    "Params": str(trial.params)[:50] + "..." if len(str(trial.params)) > 50 else str(trial.params)
                })
            
            if trials_data:
                st.dataframe(pd.DataFrame(trials_data), hide_index=True)
            
    except Exception as e:
        st.error(f"Error creating Optuna visualizations: {e}")


# ==========================================
# MAIN PAGE EXECUTION
# ==========================================

st.title("⚡ Strategy Parameter Optimizer")
st.markdown(
    "Optimize trading strategy parameters to find the best performing combinations"
)

# Load strategy versions and data files
strategy_versions = load_strategy_versions()

if not strategy_versions:
    st.warning(
        "No strategy versions found. Please create some strategies first in the Strategy Designer."
    )
    st.stop()

if not DATA_LOADING_AVAILABLE:
    st.error("Data loading not available. Please check your setup.")
    st.stop()

data_files = get_available_data_files()
if not data_files:
    st.warning(
        "No market data files found. Please download some data first in the Data Loader."
    )
    st.stop()

# Configuration Section
st.header("📋 Optimization Configuration")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Strategy Selection")

    # Strategy version selector
    strategy_options = [
        f"v{v['version']:03d} - {v.get('strategy_idea', 'Unknown')[:50]}... ({v.get('generation_mode', 'unknown')})"
        for v in strategy_versions
    ]

    selected_strategy_idx = st.selectbox(
        "Select Strategy Version:",
        range(len(strategy_options)),
        format_func=lambda x: strategy_options[x],
        help="Choose the strategy version to optimize",
    )

    selected_strategy = strategy_versions[selected_strategy_idx]

    # Show strategy info
    with st.expander("📄 Strategy Details", expanded=False):
        st.write(f"**Version:** {selected_strategy['version']}")
        st.write(f"**Idea:** {selected_strategy.get('strategy_idea', 'N/A')}")
        st.write(f"**Mode:** {selected_strategy.get('generation_mode', 'N/A')}")
        st.write(f"**Timestamp:** {selected_strategy.get('timestamp', 'N/A')}")

        # Show strategy code
        with st.expander("View Strategy Code"):
            st.code(selected_strategy["code"], language="python")

with col2:
    st.subheader("Market Data Selection")

    # Data file selector
    data_options = [
        f"{f['symbol']} - {f['timeframe']} ({f.get('total_records', 'Unknown')} records)"
        for f in data_files
    ]

    selected_data_idx = st.selectbox(
        "Select Market Data:",
        range(len(data_options)),
        format_func=lambda x: data_options[x],
        help="Choose the market data for optimization",
    )

    selected_data_file = data_files[selected_data_idx]

    # Show data info
    with st.expander("📊 Data Details", expanded=False):
        st.write(f"**Symbol:** {selected_data_file['symbol']}")
        st.write(f"**Timeframe:** {selected_data_file['timeframe']}")
        st.write(f"**Records:** {selected_data_file.get('total_records', 'Unknown')}")
        st.write(f"**File:** {Path(selected_data_file['filepath']).name}")

# Parameter Configuration Section
st.header("🎛️ Parameter Configuration")

# Extract parameters from strategy code
strategy_parameters = extract_strategy_parameters(selected_strategy["code"])

if not strategy_parameters:
    st.warning(
        "No tunable parameters found in the selected strategy. Make sure your strategy has class variables with type hints."
    )
    st.stop()

st.write(f"**Found {len(strategy_parameters)} tunable parameters:**")

# Parameter adjustment interface
param_ranges = {}
param_cols = st.columns(min(3, len(strategy_parameters)))

for i, (param_name, param_info) in enumerate(strategy_parameters.items()):
    col_idx = i % len(param_cols)

    with param_cols[col_idx]:
        st.write(f"**{param_name}**")
        st.write(f"Type: `{param_info['type']}`")
        st.write(f"Default: `{param_info['default']}`")

        # Range inputs based on parameter type
        if param_info["type"] == "int":
            min_val = st.number_input(
                f"Min {param_name}",
                value=param_info.get("min", 1),
                key=f"min_{param_name}",
            )
            max_val = st.number_input(
                f"Max {param_name}",
                value=param_info.get("max", 50),
                key=f"max_{param_name}",
            )
            step = st.number_input(
                f"Step {param_name}",
                value=param_info.get("step", 1),
                min_value=1,
                key=f"step_{param_name}",
            )

            param_ranges[param_name] = {
                "type": "int",
                "min": int(min_val),
                "max": int(max_val),
                "step": int(step),
            }

        elif param_info["type"] == "float":
            min_val = st.number_input(
                f"Min {param_name}",
                value=param_info.get("min", 0.1),
                format="%.6f",
                key=f"min_{param_name}",
            )
            max_val = st.number_input(
                f"Max {param_name}",
                value=param_info.get("max", 10.0),
                format="%.6f",
                key=f"max_{param_name}",
            )
            step = st.number_input(
                f"Step {param_name}",
                value=param_info.get("step", 0.1),
                format="%.6f",
                min_value=0.001,
                key=f"step_{param_name}",
            )

            param_ranges[param_name] = {
                "type": "float",
                "min": float(min_val),
                "max": float(max_val),
                "step": float(step),
            }

# Optimization Settings
st.header("⚙️ Optuna Optimization Settings")

opt_col1, opt_col2, opt_col3 = st.columns(3)

with opt_col1:
    num_trials = st.number_input(
        "Number of Trials",
        min_value=20,
        max_value=2000,
        value=100,
        step=100,
        help="Number of parameter combinations for Optuna to test",
    )

with opt_col2:
    optimization_metric = st.selectbox(
        "Optimization Metric",
        ["Return [%]", "Sharpe Ratio", "Win Rate [%]", "Max Drawdown [%]"],
        help="Metric to optimize for (Optuna will maximize/minimize automatically)",
    )

with opt_col3:
    st.write("**Estimated Time:**")
    estimated_time = num_trials * 0.15  # Optuna slightly slower due to overhead
    if estimated_time < 60:
        st.write(f"~{estimated_time:.0f} seconds")
    else:
        st.write(f"~{estimated_time/60:.1f} minutes")

# Advanced Optuna Settings
with st.expander("🧪 Advanced Optuna Settings", expanded=False):
    adv_col1, adv_col2 = st.columns(2)
    
    with adv_col1:
        st.write("**Sampler Configuration:**")
        sampler_type = st.selectbox(
            "Sampler Algorithm",
            ["TPE (Tree Parzen Estimator)", "Random", "CMA-ES"],
            help="TPE is recommended for most cases. CMA-ES for continuous parameters."
        )
        
        n_startup_trials = st.number_input(
            "Startup Trials (Random)",
            min_value=5,
            max_value=50,
            value=10,
            help="Number of random trials before smart sampling starts"
        )
    
    with adv_col2:
        st.write("**Pruner Configuration:**")
        use_pruning = st.checkbox(
            "Enable Early Stopping",
            value=True,
            help="Stop unpromising trials early to save time"
        )
        
        if use_pruning:
            pruner_patience = st.number_input(
                "Pruning Patience",
                min_value=3,
                max_value=20,
                value=5,
                help="Number of trials to wait before pruning decisions"
            )
    
    st.write("**Optimization Info:**")
    st.info("""
    🔬 **Optuna Features:**
    - **TPE Sampler**: Learns from previous trials to suggest better parameters
    - **Pruning**: Stops bad trials early to focus on promising ones  
    - **Parameter Importance**: Shows which parameters matter most
    - **Real-time Progress**: Live updates of best results found
    """)

# Run Optimization
optuna_button_col1, optuna_button_col2 = st.columns([3, 1])

with optuna_button_col1:
    start_optuna = st.button("🚀 Start Optuna Optimization", type="primary", use_container_width=True)

with optuna_button_col2:
    if st.button("🔄 Reset Session", help="Clear previous optimization results"):
        if "optimization_results" in st.session_state:
            del st.session_state.optimization_results
        if "optimization_config" in st.session_state:
            del st.session_state.optimization_config
        st.rerun()

if start_optuna:
    # Pre-optimization validation
    if not param_ranges:
        st.error("❌ No parameters detected for optimization!")
        st.info(
            "💡 Your strategy should have parameters like 'period = 20' or 'threshold = 0.5'"
        )

        # Offer to create a test strategy
        if st.button("🧪 Create Test Strategy for Debugging"):
            test_strategy = """
from backtesting import Strategy
import talib
import numpy as np

class SimpleMovingAverageCrossover(Strategy):
    # Tunable parameters - these will be optimized
    short_period = 10    # Short moving average period
    long_period = 30     # Long moving average period
    risk_percent = 0.02  # Risk 2% of equity per trade
    
    def init(self):
        # Calculate moving averages using TA-Lib
        self.short_ma = self.I(talib.SMA, self.data.Close, self.short_period)
        self.long_ma = self.I(talib.SMA, self.data.Close, self.long_period)
    
    def next(self):
        # Position sizing based on risk percentage
        size = self.equity * self.risk_percent / self.data.Close[-1]
        
        # Buy when short MA crosses above long MA
        if self.short_ma[-1] > self.long_ma[-1] and self.short_ma[-2] <= self.long_ma[-2]:
            if not self.position:
                self.buy(size=size)
        
        # Sell when short MA crosses below long MA
        elif self.short_ma[-1] < self.long_ma[-1] and self.short_ma[-2] >= self.long_ma[-2]:
            if self.position:
                self.position.close()
"""

            # Save test strategy as a new version
            from datetime import datetime

            test_version = {
                "version": len(strategy_versions) + 1,
                "code": test_strategy.strip(),
                "generation_mode": "test",
                "base_version": None,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "strategy_idea": "Simple Moving Average Crossover - Test Strategy for Optimization",
            }

            # Save to versions directory
            saved_path = save_optimized_strategy(test_version)
            if saved_path:
                st.success("🧪 Test strategy created!")
                st.info(
                    "Refresh the page and select the test strategy to try optimization."
                )
                st.code(test_strategy)
            else:
                st.error("Failed to create test strategy")

        st.stop()

    # Show debug information
    # with st.expander("🔍 Debug Information", expanded=False):
    #     st.write("**Detected Parameters:**")
    #     if param_ranges:
    #         for param_name, param_info in param_ranges.items():
    #             default_val = param_info.get("default", "N/A")
    #             param_type = param_info.get("type", "unknown")
    #             min_val = param_info.get("min", "N/A")
    #             max_val = param_info.get("max", "N/A")
    #             st.write(
    #                 f"• **{param_name}**: {param_type} = {default_val} (range: {min_val} - {max_val})"
    #             )
    #     else:
    #         st.warning("No parameters detected!")

    #     st.write("**Strategy Code Sample:**")
    #     code_sample = (
    #         selected_strategy["code"][:800] + "..."
    #         if len(selected_strategy["code"]) > 800
    #         else selected_strategy["code"]
    #     )
    #     st.code(code_sample)

    #     # Add a parameter detection test
    #     if st.button("🔍 Test Parameter Detection"):
    #         st.write("**Raw Parameter Detection Results:**")
    #         test_params = extract_strategy_parameters(selected_strategy["code"])
    #         st.json(test_params)

    #         # Show which lines contain potential parameters
    #         st.write("**Lines that might contain parameters:**")
    #         lines = selected_strategy["code"].split("\n")
    #         for i, line in enumerate(lines):
    #             if (
    #                 "=" in line
    #                 and any(c.isdigit() for c in line)
    #                 and not line.strip().startswith("#")
    #             ):
    #                 st.code(f"Line {i+1}: {line}")

    # Load and validate data
    with st.spinner("Loading market data..."):
        try:
            data = load_data_from_file(selected_data_file["filepath"])

            if data is None or data.empty:
                st.error("Failed to load market data")
                st.stop()

            if not validate_data_for_backtesting(data):
                st.error("Market data is not suitable for backtesting")
                st.stop()

            data = prepare_data_for_backtesting(data)
            st.success(f"✅ Loaded {len(data)} data points")

        except Exception as e:
            st.error(f"Error loading data: {e}")
            st.stop()

    # Run optimization
    st.subheader("🔄 Running Optuna Optimization...")

    # Get advanced settings with defaults (from global variables or session state)
    default_sampler = globals().get('sampler_type', 'TPE (Tree Parzen Estimator)')
    default_startup = globals().get('n_startup_trials', 10) 
    default_pruning = globals().get('use_pruning', True)
    default_patience = globals().get('pruner_patience', 5)

    if 'optimization_config' in st.session_state:
        # Use previous settings if available
        prev_config = st.session_state.optimization_config
        selected_sampler = prev_config.get('sampler_type', default_sampler)
        selected_startup = prev_config.get('n_startup_trials', default_startup)
        selected_pruning = prev_config.get('use_pruning', default_pruning)
        selected_patience = prev_config.get('pruner_patience', default_patience)
    else:
        # Use current settings
        selected_sampler = default_sampler
        selected_startup = default_startup  
        selected_pruning = default_pruning
        selected_patience = default_patience

    start_time = time.time()
    results = optimize_strategy(
        code=selected_strategy["code"], 
        data=data, 
        param_ranges=param_ranges, 
        num_trials=num_trials, 
        optimization_metric=optimization_metric,
        sampler_type=selected_sampler,
        n_startup_trials=selected_startup,
        use_pruning=selected_pruning,
        pruner_patience=selected_patience,
    )
    end_time = time.time()

    # Store results in session state with Optuna configuration
    st.session_state.optimization_results = results
    st.session_state.optimization_config = {
        "strategy": selected_strategy,
        "data_file": selected_data_file,
        "param_ranges": param_ranges,
        "num_trials": num_trials,
        "metric": optimization_metric,
        "execution_time": end_time - start_time,
        "sampler_type": selected_sampler,
        "n_startup_trials": selected_startup,
        "use_pruning": selected_pruning,
        "pruner_patience": selected_patience,
        "optimizer": "Optuna"
    }

# Display Results
if "optimization_results" in st.session_state and st.session_state.optimization_results:
    results = st.session_state.optimization_results
    config = st.session_state.optimization_config

    st.header("📊 Optimization Results")

    # Filter successful results
    successful_results = [r for r in results if r.get("return_pct", -999) > -999]
    failed_count = len(results) - len(successful_results)

    # Summary metrics
    summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

    with summary_col1:
        st.metric("Total Trials", len(results))

    with summary_col2:
        st.metric("Successful", len(successful_results))

    with summary_col3:
        st.metric("Failed", failed_count)

    with summary_col4:
        st.metric("Execution Time", f"{config['execution_time']:.1f}s")

    if successful_results:
        # Find best result
        if config['metric'] == 'Return [%]':
            metric_key = "return_pct"
        elif config['metric'] == 'Sharpe Ratio':
            metric_key = "sharpe_ratio"
        elif config['metric'] == 'Win Rate [%]':
            metric_key = "win_rate"
        else:
            metric_key = "return_pct"

        if metric_key == "max_drawdown_pct":
            # For drawdown, lower is better
            best_result = min(
                successful_results, key=lambda x: abs(x.get("max_drawdown", 999))
            )
        else:
            # For other metrics, higher is better

            best_result = max(successful_results, key=lambda x: x.get(metric_key, -999))

        # Display best parameters
        # st.subheader("🏆 Best Parameters Found")

        # best_col1, best_col2 = st.columns(2)

        # with best_col1:
        #     st.write("**Optimal Parameters:**")
        #     for param_name, param_value in best_result["parameters"].items():
        #         st.write(f"• **{param_name}:** `{param_value}`")

        # with best_col2:
        #     st.write("**Performance Metrics:**")
        #     st.write(f"• **Return:** {best_result['return_pct']:.2f}%")
        #     st.write(f"• **Sharpe Ratio:** {best_result['sharpe_ratio']:.3f}")
        #     st.write(f"• **Max Drawdown:** {best_result['max_drawdown']:.2f}%")
        #     st.write(f"• **Win Rate:** {best_result['win_rate']:.1f}%")
        #     st.write(f"• **Total Trades:** {best_result['total_trades']}")

        # Optimization chart
        st.subheader("📈 Optimization Progress")
        chart = create_optimization_results_chart(successful_results, config["metric"])
        st.plotly_chart(chart, use_container_width=True)
        
        # Add Optuna-specific advanced visualizations
        create_optuna_advanced_charts()

        # Results table
        st.subheader("📋 Top 10 Results")

        # Create results dataframe
        results_data = []
        for result in successful_results:
            row = {"Trial": result["trial"]}
            row.update(result["parameters"])
            row.update(
                {
                    "Return [%]": result["return_pct"],
                    "Sharpe Ratio": result["sharpe_ratio"],
                    "Max Drawdown [%]": result["max_drawdown"],
                    "Win Rate [%]": result["win_rate"],
                    "Trades": result["total_trades"],
                }
            )
            results_data.append(row)

        results_df = pd.DataFrame(results_data)

        # Sort by optimization metric
        if metric_key == "max_drawdown_pct":
            results_df = results_df.sort_values("Max Drawdown [%]", ascending=True)
        else:
            sort_column = config["metric"]
            results_df = results_df.sort_values(sort_column, ascending=False)

        # Display top 10
        st.dataframe(results_df.head(10), use_container_width=True)

        # Download results
        csv = results_df.to_csv(index=False)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"optimization_results_v{config['strategy']['version']}_{timestamp}.csv"
        st.download_button(
            label="📥 Download Full Results",
            data=csv,
            file_name=csv_filename,
            mime="text/csv",
        )

        # Final backtest with best parameters
        st.subheader("🎯 Final Backtest with Best Parameters")
        
        st.write("**Optimized Parameters:**")
        param_cols = st.columns(min(4, len(best_result["parameters"])))
        for i, (param_name, param_value) in enumerate(best_result["parameters"].items()):
            with param_cols[i % len(param_cols)]:
                st.metric(param_name, f"{param_value}")

        with st.spinner("Running comprehensive final backtest..."):
                # Create optimized strategy code with best parameters
                optimized_code = config["strategy"]["code"]
                
                # Apply parameter replacements using the same logic as in optimization
                for param_name, param_value in best_result["parameters"].items():
                    # Use multiple replacement patterns
                    patterns = [
                        rf"(\s+{param_name}\s*=\s*)[0-9.]+(\s*#.*)?$",
                        rf"(\s+{param_name}\s*:\s*\w+\s*=\s*)[0-9.]+(\s*#.*)?$",
                        rf"({param_name}\s*=\s*)[0-9.]+(\s*[,)])?",
                    ]
                    
                    for pattern in patterns:
                        replacement = rf"\g<1>{param_value}\g<2>"
                        new_code = re.sub(pattern, replacement, optimized_code, flags=re.MULTILINE)
                        if new_code != optimized_code:
                            optimized_code = new_code
                            break
                
                # Run comprehensive backtest with plot generation
                try:
                    stats, plot_html, error = run_optimized_backtest_and_plot(
                        optimized_code,
                        config["data_file"]["filepath"],
                        best_result["parameters"]
                    )

                    # Ensure the the values from stats is string or float because round up can't for string ":03d"
                    for key, value in stats.items():
                        if isinstance(value, str):
                            stats[key] = value.strip()
                        elif isinstance(value, (int, float)):
                            stats[key] = round(value, 3)
                    
                    if error:
                        
                        st.error(f"Final backtest failed: {error}")
                        st.code(optimized_code, language="python")
                    else:
                        st.success("✅ Final backtest completed successfully!")
                        
                        # Store results in session state
                        st.session_state.final_backtest_stats = stats
                        st.session_state.final_backtest_plot = plot_html
                        st.session_state.optimized_strategy_code = optimized_code
                        
                        # Display results in tabs
                        tab1, tab2, tab3 = st.tabs(["📊 Results", "📈 Performance Plot", "💻 Optimized Code"])
                        
                        with tab1:
                            # Display key metrics in columns
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric(
                                    "Total Return",
                                    f"{stats.get('Return [%]', 0):.2f}%",
                                    delta=f"{stats.get('Return [%]', 0) - stats.get('Buy & Hold Return [%]', 0):.2f}% vs B&H"
                                )
                            with col2:
                                st.metric(
                                    "Final Equity",
                                    f"${stats.get('Equity Final [$]', 0):,.2f}",
                                    delta=f"${stats.get('Equity Final [$]', 0) - START_EQUITY:,.2f}"
                                )
                            
                            with col3:
                                st.metric("Max Drawdown", f"{stats.get('Max. Drawdown [%]', 0):.2f}%")
                            
                            with col4:

                                win_rate = stats.get('Win Rate [%]', 0)
                                if isinstance(win_rate, str):
                                    st.metric("Win Rate", f"{win_rate}")
                                else:
                                    st.metric("Win Rate", f"{win_rate:.2f}%")

                            # Additional detailed statistics
                            # st.subheader("📈 Performance Comparison")
                            
                            # comp_col1, comp_col2 = st.columns(2)
                            
                            # with comp_col1:
                            #     st.write("**Before Optimization:**")
                            #     orig_result = successful_results[0] if successful_results else {}
                            #     st.write(f"• Return: {orig_result.get('return_pct', 0)}%")
                            #     st.write(f"• Sharpe: {orig_result.get('sharpe_ratio', 0)}")
                            #     st.write(f"• Drawdown: {orig_result.get('max_drawdown', 0)}%")
                            #     st.write(f"• Win Rate: {orig_result.get('win_rate', 0)}%")

                            # with comp_col2:
                            #     st.write("**After Optimization:**")
                            #     st.write(f"• Return: {stats.get('Return [%]', 0)}%")
                            #     st.write(f"• Sharpe: {stats.get('Sharpe Ratio', 0)}")
                            #     st.write(f"• Drawdown: {stats.get('Max. Drawdown [%]', 0)}%")
                            #     st.write(f"• Win Rate: {stats.get('Win Rate [%]', 0)}%")

                            # # Improvement metrics
                            # if orig_result:
                            #     st.subheader("🚀 Optimization Improvements")
                            #     improvement_col1, improvement_col2, improvement_col3 = st.columns(3)

                            #     return_improvement = stats.get('Return [%]', 0) - orig_result.get('return_pct', 0)
                            #     sharpe_improvement = stats.get('Sharpe Ratio', 0) - orig_result.get('sharpe_ratio', 0)
                            #     drawdown_improvement = orig_result.get('max_drawdown', 0) - stats.get('Max. Drawdown [%]', 0)

                            #     with improvement_col1:
                            #         st.metric("Return Improvement", f"{return_improvement}%")
                            #     with improvement_col2:
                            #         st.metric("Sharpe Improvement", f"{sharpe_improvement}")
                            #     with improvement_col3:
                            #         st.metric("Drawdown Reduction", f"{drawdown_improvement}%")
                            
                            # Additional statistics
                            with st.expander("📊 Detailed Statistics", expanded=False):
                                detail_col1, detail_col2 = st.columns(2)

                                with detail_col1:
                                    st.write("**Trading Statistics:**")
                                    st.write(f"• Number of Trades: {stats.get('# Trades', 0)}")
                                    st.write(f"• Average Trade: {stats.get('Avg. Trade [%]', 0)}%")
                                    st.write(f"• Best Trade: {stats.get('Best Trade [%]', 0)}%")
                                    st.write(f"• Worst Trade: {stats.get('Worst Trade [%]', 0)}%")
                                    st.write(f"• Avg. Trade Duration: {stats.get('Avg. Trade Duration', 'N/A')}")
                                
                                with detail_col2:
                                    st.write("**Risk Metrics:**")
                                    st.write(f"• Sortino Ratio: {stats.get('Sortino Ratio', 0)}")
                                    st.write(f"• Calmar Ratio: {stats.get('Calmar Ratio', 0)}")
                                    st.write(f"• Max. Drawdown Duration: {stats.get('Max. Drawdown Duration', 'N/A')}")
                                    st.write(f"• Volatility (Ann.): {stats.get('Volatility [%]', 'N/A')}")
                                    st.write(f"• Exposure Time: {stats.get('Exposure Time [%]', 'N/A')}%")
                        
                        with tab2:
                            if plot_html:
                                st.subheader("📈 Strategy Performance Visualization")
                                
                                # Display the interactive plot
                                if plot_html.startswith("<div"):
                                    # Matplotlib-based plot
                                    st.markdown(plot_html, unsafe_allow_html=True)
                                else:
                                    # Backtesting library HTML plot
                                    import streamlit.components.v1 as components
                                    components.html(plot_html, height=600, width=2000, scrolling=True)

                                
                                
                                st.info("� This plot shows the optimized strategy's performance with entry/exit points and portfolio evolution.")
                            else:
                                st.warning("Plot could not be generated.")
                        
                        with tab3:
                            st.subheader("💻 Optimized Strategy Code")
                            
                            # Show parameter changes
                            st.write("**Parameter Changes Applied:**")
                            changes_col1, changes_col2 = st.columns(2)
                            
                            with changes_col1:
                                st.write("**Original → Optimized:**")
                                for param_name, new_value in best_result["parameters"].items():
                                    # Try to find original value in the parameter ranges
                                    original_value = config["param_ranges"].get(param_name, {}).get("default", "Unknown")
                                    st.write(f"• `{param_name}`: {original_value} → **{new_value}**")
                            
                            with changes_col2:
                                st.write("**Performance Impact:**")
                                st.write(f"• Optimization Trials: {len(results)}")
                                st.write(f"• Success Rate: {len(successful_results)}/{len(results)} ({100*len(successful_results)/len(results):.1f}%)")
                                st.write(f"• Best Trial: #{best_result['trial']}")
                                st.write(f"• Metric Optimized: {config['metric']}")
                            
                            # Display the optimized code
                            with st.expander("📋 Complete Optimized Code", expanded=True):
                                st.code(optimized_code, language="python")
                            
                            # Download button
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            safe_filename = f"optimized_strategy_v{config['strategy']['version']}_{timestamp}.py"
                            st.download_button(
                                label="📥 Download Optimized Strategy",
                                data=optimized_code,
                                file_name=safe_filename,
                                mime="text/plain",
                                use_container_width=True
                            )
                        
                        # Save optimized strategy button
                        if st.button("💾 Save Optimized Strategy to Library", type="secondary", use_container_width=True):
                            # Save as new version
                            from datetime import datetime
                            optimized_version = {
                                "version": len(strategy_versions) + 1,
                                "code": optimized_code,
                                "generation_mode": "optimized",
                                "base_version": config["strategy"]["version"],
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "strategy_idea": f"Optimized: {config['strategy'].get('strategy_idea', 'Unknown')}",
                                "optimization_results": {
                                    "best_parameters": best_result["parameters"],
                                    "performance": {
                                        "return_pct": stats['Return [%]'],
                                        "sharpe_ratio": stats['Sharpe Ratio'],
                                        "max_drawdown": stats['Max. Drawdown [%]'],
                                        "win_rate": stats['Win Rate [%]']
                                    },
                                    "trials": len(results),
                                    "success_rate": f"{100*len(successful_results)/len(results):.1f}%",
                                    "metric": config["metric"]
                                }
                            }
                            
                            saved_path = save_optimized_strategy(optimized_version)
                            if saved_path:
                                st.success("💾 Optimized strategy saved to library!")
                                st.write(f"**Saved to:** `{saved_path}`")
                                st.write("You can now use this optimized version in the Strategy Designer.")
                                st.balloons()
                            else:
                                st.error("Failed to save optimized strategy.")
                
                except Exception as e:
                    st.error(f"Error running final backtest: {str(e)}")
                    with st.expander("Debug Information"):
                        st.write("**Error Details:**")
                        st.code(str(e))
                        st.write("**Optimized Code:**")
                        st.code(optimized_code, language="python")

    else:
        st.error(
            "All optimization trials failed. Please check your parameter ranges and strategy code."
        )

else:
    st.info(
        "Configure your optimization settings above and click 'Start Optimization' to begin."
    )
