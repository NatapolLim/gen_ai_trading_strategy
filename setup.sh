#!/bin/bash

# Setup script for Collaborative AI Strategy Designer
# This script helps you get started quickly

echo "🚀 Collaborative AI Strategy Designer Setup"
echo "==========================================="

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

echo "✅ Python 3 found: $(python3 --version)"

# Check if pip is available
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 is not installed. Please install pip."
    exit 1
fi

echo "✅ pip3 found"

# Create virtual environment (optional but recommended)
read -p "🤔 Create a virtual environment? (recommended) [y/N]: " create_venv

if [[ $create_venv =~ ^[Yy]$ ]]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    
    echo "🔧 Activating virtual environment..."
    source venv/bin/activate
    
    echo "✅ Virtual environment created and activated"
    echo "💡 To activate it later, run: source venv/bin/activate"
fi

# Install requirements
echo "📦 Installing required packages..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ All packages installed successfully!"
else
    echo "❌ Package installation failed. Please check the error messages above."
    exit 1
fi

# Run setup test
echo "🧪 Running setup tests..."
python3 test_setup.py

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Setup completed successfully!"
    echo ""
    echo "🔑 Next step: Set up your OpenAI API key"
    echo "   Option 1: export OPENAI_API_KEY=your_key_here"
    echo "   Option 2: Copy .streamlit/secrets.toml.template to .streamlit/secrets.toml and add your key"
    echo ""
    echo "🚀 To start the application:"
    echo "   streamlit run app.py"
    echo ""
    echo "📖 For more information, see README.md"
else
    echo "❌ Setup test failed. Please check the error messages above."
    exit 1
fi
