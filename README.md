# Collaborative AI Strategy Designer

An interactive Streamlit application that uses LangGraph to facilitate collaborative trading strategy development between users and AI agents. The app generates, refines, and validates trading strategy code automatically.

## Features

- **AI-Powered Code Generation**: Generate initial trading strategy code from high-level ideas
- **Interactive Code Refinement**: Edit and refine generated code in a user-friendly interface
- **Automated Validation Loop**: Self-correcting validation system that fixes code errors automatically
- **Real-time Progress Tracking**: Visual feedback during the validation process
- **Strategy Download**: Export validated strategy code for use

## Architecture

The application uses a LangGraph workflow with the following components:

1. **Initial Code Generation**: AI agent generates strategy code from user input
2. **Human Refinement**: User can review and modify the generated code
3. **Validation Loop**:
   - Code execution node attempts to run the strategy
   - If errors occur, correction node fixes the code
   - Loop continues until code is validated or max attempts reached

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Set up your OpenAI API key:
   - Option 1: Set environment variable `export OPENAI_API_KEY=your_api_key_here`
   - Option 2: Enter it in the Streamlit app sidebar

## Usage

1. Start the Streamlit application:

```bash
streamlit run app.py
```

2. Open your browser to the provided URL (typically `http://localhost:8501`)

3. Follow the workflow:
   - **Step 1**: Enter a high-level strategy idea (e.g., "RSI momentum strategy")
   - **Step 2**: Review and optionally modify the generated code
   - **Step 3**: Click "Validate and Finalize Code" to start the automated validation
   - **Step 4**: Download your validated strategy code

## Example Strategy Ideas

- "RSI momentum strategy that buys when RSI < 30 and sells when RSI > 70"
- "Moving average crossover strategy with 20 and 50 day periods"
- "Bollinger bands mean reversion strategy"
- "MACD signal line crossover strategy"
- "Support and resistance breakout strategy"

## Code Structure

### Key Components

- **GraphState**: TypedDict managing data flow through the validation graph
- **agent_correction_node**: Fixes code when validation fails
- **code_execution_node**: Validates code by running backtests
- **Validation Graph**: LangGraph workflow orchestrating the correction loop
- **Streamlit UI**: Interactive interface for user interaction

### Mock Data

The application uses generated mock OHLC data for validation:

- 1 year of daily data
- Realistic price movements with 2% daily volatility
- Proper OHLC relationships maintained

## Error Handling

The validation system handles common errors:

- Syntax errors
- Missing imports
- Incorrect backtesting.py API usage
- Variable naming issues
- Logic errors

Maximum of 5 correction attempts to prevent infinite loops.

## Dependencies

- **streamlit**: Web application framework
- **langgraph**: Workflow orchestration
- **langchain-openai**: LLM integration
- **backtesting**: Trading strategy backtesting library
- **pandas**: Data manipulation
- **numpy**: Numerical computations

## Configuration

### API Key Setup

You can provide your OpenAI API key in several ways:

1. Environment variable: `OPENAI_API_KEY=your_key`
2. Streamlit secrets: Create `.streamlit/secrets.toml`:

   ```toml
   OPENAI_API_KEY = "your_key_here"
   ```

3. Sidebar input in the application

### Customization

You can customize the application by modifying:

- **Model selection**: Change the OpenAI model in `initialize_llm()`
- **Mock data**: Modify `create_mock_data()` for different market conditions
- **Validation attempts**: Adjust the maximum iterations in `should_continue()`
- **System prompts**: Customize AI behavior in generation and correction functions

## Troubleshooting

### Common Issues

1. **API Key Error**: Ensure your OpenAI API key is properly set
2. **Import Errors**: Make sure all dependencies are installed with `pip install -r requirements.txt`
3. **Validation Failures**: Check that the generated code follows backtesting.py conventions

### Debug Mode

For detailed error information, you can run Streamlit in debug mode:

```bash
streamlit run app.py --logger.level=debug
```

## Contributing

Feel free to contribute improvements:

- Enhanced error handling
- Additional validation checks
- Support for more strategy types
- UI/UX improvements

## License

This project is provided as-is for educational and development purposes.
