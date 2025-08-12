"""
Data Loading Page for Collaborative AI Strategy Designer

This page allows users to download real market data from Binance,
manage downloaded data files, and select data for backtesting.
"""

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta, date
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set page config for this page
st.set_page_config(page_title="Data Loader", page_icon="📊", layout="wide")

# Import our data loading functions
try:
    from data_loader import (
        SYMBOLS,
        TIMEFRAMES,
        DATA_DIR,
        BINANCE_AVAILABLE,
        download_binance_data,
        save_data_to_file,
        load_data_from_file,
        get_available_data_files,
        delete_data_file,
        validate_data_for_backtesting,
        prepare_data_for_backtesting,
    )
except ImportError:
    st.error("❌ Data loading functionality not available. Please check your setup.")
    st.stop()


def estimate_data_points(duration_days: int, timeframe: str) -> int:
    """Estimate number of data points for given duration and timeframe"""
    minutes_per_day = 24 * 60

    timeframe_minutes = {
        "1m": 1,
        "5m": 5,
        "15m": 15,
        "30m": 30,
        "1h": 60,
        "4h": 240,
        "1d": 1440,
        "1w": 10080,
    }

    minutes = timeframe_minutes.get(timeframe, 60)
    return int((duration_days * minutes_per_day) / minutes)


def estimate_file_size(data_points: int) -> float:
    """Estimate file size in MB"""
    # Rough estimate: ~100 bytes per data point
    return (data_points * 100) / (1024 * 1024)


def download_data_with_progress(
    symbol: str, timeframe: str, start_date: datetime, end_date: datetime
):
    """Download data with progress bar"""
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        status_text.text("Starting download...")
        progress_bar.progress(10)

        # Download data
        data = download_binance_data(
            symbol=symbol, timeframe=timeframe, start_date=start_date, end_date=end_date
        )

        if data is None or data.empty:
            status_text.text("❌ Download failed")
            return None

        progress_bar.progress(70)
        status_text.text("Saving data to file...")

        # Save data
        file_path = save_data_to_file(data, symbol, timeframe, start_date, end_date)
        progress_bar.progress(100)
        status_text.text("✅ Download completed!")

        return file_path

    except Exception as e:
        status_text.text(f"❌ Error: {str(e)}")
        return None


def show_download_section():
    """Section for downloading new data"""
    st.header("Download Market Data")

    if not BINANCE_AVAILABLE:
        st.warning("Binance library not available. Cannot download new data.")
        return

    col1, col2 = st.columns(2)

    with col1:
        # Symbol selection
        symbol = st.selectbox(
            "Select Trading Pair",
            SYMBOLS,
            index=0,
            help="Choose the cryptocurrency trading pair",
        )

        # Timeframe selection
        timeframe = st.selectbox(
            "Select Timeframe",
            TIMEFRAMES,
            index=TIMEFRAMES.index("1h"),
            help="Data granularity - smaller timeframes have more data points",
        )

        # Handle None values
        if symbol is None:
            symbol = SYMBOLS[0]
        if timeframe is None:
            timeframe = "1h"

        # Date range selection
        end_date = st.date_input(
            "End Date",
            value=date.today(),
            max_value=date.today(),
            help="Latest date for data collection",
        )

        # Duration selection
        duration_options = {
            "1 week": 7,
            "2 weeks": 14,
            "1 month": 30,
            "3 months": 90,
            "6 months": 180,
            "1 year": 365,
            "2 years": 730,
            "3 years": 1095,
            "5 years": 1825,
        }

        duration_label = st.selectbox(
            "Data Duration",
            list(duration_options.keys()),
            index=2,  # Default to 1 month
            help="How far back to collect data",
        )

        if duration_label is None:
            duration_label = "1 month"

        duration_days = duration_options[duration_label]

        # Calculate start date
        start_date = end_date - timedelta(days=duration_days)

        # Data estimate
        estimated_points = estimate_data_points(duration_days, timeframe)
        estimated_size = estimate_file_size(estimated_points)

        st.info(
            f"📊 Estimated: {estimated_points:,} data points (~{estimated_size:.1f} MB)"
        )

        # Download button
        if st.button("📥 Download Data", type="primary"):
            if symbol and timeframe:
                start_datetime = datetime.combine(start_date, datetime.min.time())
                end_datetime = datetime.combine(end_date, datetime.min.time())

                file_path = download_data_with_progress(
                    symbol, timeframe, start_datetime, end_datetime
                )

                if file_path:
                    st.success(f"✅ Data downloaded successfully!")
                    st.success(f"📁 Saved to: {file_path}")
                else:
                    st.error("❌ Download failed. Please try again.")
            else:
                st.error("Please select symbol and timeframe")

    with col2:
        st.subheader("Download Information")
        st.write("**Data Source:** Binance API")
        st.write("**Format:** OHLCV (Open, High, Low, Close, Volume)")
        st.write("**Storage:** Local CSV files")

        # Show timeframe information
        st.write("**Timeframe Details:**")
        timeframe_info = {
            "1m": "1 minute - Very detailed, large files",
            "5m": "5 minutes - Good for scalping",
            "15m": "15 minutes - Good for short-term",
            "30m": "30 minutes - Balanced detail",
            "1h": "1 hour - Popular for day trading",
            "4h": "4 hours - Good for swing trading",
            "1d": "1 day - Good for position trading",
            "1w": "1 week - For long-term analysis",
        }

        for tf, description in timeframe_info.items():
            if tf == timeframe:
                st.write(f"**{tf}:** {description}")
            else:
                st.write(f"{tf}: {description}")


def show_data_management_section():
    """Section for managing downloaded data"""
    st.header("Manage Downloaded Data")

    # Get available files
    try:
        data_files = get_available_data_files()
    except Exception as e:
        st.error(f"Error loading data files: {e}")
        data_files = []

    if not data_files:
        st.info("No data files found. Download some data first!")
        return

    st.write(f"**Found {len(data_files)} data files:**")

    # Display files in a table format
    file_data = []
    for file_info in data_files:
        # Extract filename from filepath
        filepath = file_info.get("filepath", "")
        filename = Path(filepath).name if filepath else "Unknown"

        file_data.append(
            {
                "Symbol": file_info.get("symbol", "Unknown"),
                "Timeframe": file_info.get("timeframe", "Unknown"),
                "Records": file_info.get("total_records", "Unknown"),
                "Size": file_info.get("filesize", "Unknown"),
                "Created": file_info.get("created_date", "Unknown"),
                "File": filename,
            }
        )

    df_files = pd.DataFrame(file_data)
    st.dataframe(df_files, use_container_width=True)

    # File operations
    st.subheader("File Operations")

    col1, col2 = st.columns(2)

    with col1:
        # Select file to delete
        if data_files:
            file_options = [
                f"{f['symbol']} - {f['timeframe']} ({f.get('total_records', '?')} records)"
                for f in data_files
            ]

            selected_file_idx = st.selectbox(
                "Select file to delete:",
                range(len(file_options)),
                format_func=lambda x: file_options[x],
            )

            if st.button("🗑️ Delete Selected File", type="secondary"):
                if selected_file_idx is not None:
                    selected_file = data_files[selected_file_idx]
                    try:
                        filepath = selected_file.get("filepath", "")
                        filename = Path(filepath).name if filepath else "Unknown file"

                        if delete_data_file(selected_file["filepath"]):
                            st.success(f"✅ Deleted {filename}")
                            st.rerun()
                        else:
                            st.error("❌ Failed to delete file")
                    except Exception as e:
                        st.error(f"❌ Error deleting file: {e}")

    with col2:
        # Cleanup operations
        if st.button("🧹 Clear All Data Files", type="secondary"):
            if "confirm_delete_all" not in st.session_state:
                st.session_state.confirm_delete_all = False

            if not st.session_state.confirm_delete_all:
                st.session_state.confirm_delete_all = True
                st.warning("⚠️ This will delete ALL data files. Click again to confirm!")
                st.rerun()
            else:
                try:
                    deleted_count = 0
                    for file_info in data_files:
                        if delete_data_file(file_info["filepath"]):
                            deleted_count += 1

                    st.success(f"✅ Deleted {deleted_count} files")
                    st.session_state.confirm_delete_all = False
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error during cleanup: {e}")

        # Show data directory info
        st.write(f"**Data Directory:** `{DATA_DIR}`")
        if DATA_DIR.exists():
            total_files = len(list(DATA_DIR.glob("*.csv")))
            st.write(f"**Total CSV files:** {total_files}")


def create_price_chart(df: pd.DataFrame, symbol: str, timeframe: str):
    """Create interactive price chart"""
    # Create subplot with secondary y-axis
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Price", "Volume"),
        row_heights=[0.7, 0.3],
    )

    # Add candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
        ),
        row=1,
        col=1,
    )

    # Add volume chart
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color="rgba(158,202,225,0.8)",
        ),
        row=2,
        col=1,
    )

    # Update layout
    fig.update_layout(
        title=f"{symbol} {timeframe} - {len(df)} data points",
        xaxis_rangeslider_visible=False,
        height=600,
        showlegend=False,
    )

    # Update y-axes labels
    fig.update_yaxes(title_text="Price (USDT)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    st.plotly_chart(fig, use_container_width=True)


def show_data_preview_section():
    """Section for previewing downloaded data"""
    st.header("Preview Market Data")

    # Get available files
    try:
        data_files = get_available_data_files()
    except Exception as e:
        st.error(f"Error loading data files: {e}")
        return

    if not data_files:
        st.info("No data files found. Download some data first!")
        return

    # File selector
    file_options = [
        f"{f['symbol']} - {f['timeframe']} ({f.get('total_records', '?')} records)"
        for f in data_files
    ]

    selected_file_idx = st.selectbox(
        "Select file to preview:",
        range(len(file_options)),
        format_func=lambda x: file_options[x],
    )

    if selected_file_idx is None:
        return

    selected_file = data_files[selected_file_idx]

    # Load and display data
    try:
        with st.spinner("Loading data..."):
            df = load_data_from_file(selected_file["filepath"])

        if df is None or df.empty:
            st.error("Failed to load data or file is empty")
            return

        # Show data info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Symbol", selected_file["symbol"])
        with col2:
            st.metric("Timeframe", selected_file["timeframe"])
        with col3:
            st.metric("Records", len(df))
        with col4:
            st.metric("Date Range", f"{len(df)} periods")

        # Validate data for backtesting
        validation_result = validate_data_for_backtesting(df)
        if validation_result:
            st.success("✅ Data is valid for backtesting")
        else:
            st.warning("⚠️ Data validation issues detected")

        # Create tabs for different views
        tab1, tab2, tab3 = st.tabs(["📈 Chart", "📊 Data Table", "📋 Statistics"])

        with tab1:
            # Interactive chart
            create_price_chart(df, selected_file["symbol"], selected_file["timeframe"])

        with tab2:
            # Data table
            st.subheader("Raw Data")
            st.write("**First 10 rows:**")
            st.dataframe(df.head(10))
            st.write("**Last 10 rows:**")
            st.dataframe(df.tail(10))

            # Download option
            csv = df.to_csv(index=True)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=f"{selected_file['symbol']}_{selected_file['timeframe']}.csv",
                mime="text/csv",
            )

        with tab3:
            # Statistical summary
            st.subheader("Statistical Summary")

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Price Statistics:**")
                st.write(f"• Highest Price: ${df['High'].max():.4f}")
                st.write(f"• Lowest Price: ${df['Low'].min():.4f}")
                st.write(f"• Average Close: ${df['Close'].mean():.4f}")
                st.write(f"• Price Range: ${df['High'].max() - df['Low'].min():.4f}")

                # Price change
                price_change = df["Close"].iloc[-1] - df["Close"].iloc[0]
                price_change_pct = (price_change / df["Close"].iloc[0]) * 100
                st.write(
                    f"• Total Change: ${price_change:.4f} ({price_change_pct:.2f}%)"
                )

            with col2:
                st.write("**Volume Statistics:**")
                st.write(f"• Average Volume: {df['Volume'].mean():,.0f}")
                st.write(f"• Max Volume: {df['Volume'].max():,.0f}")
                st.write(f"• Min Volume: {df['Volume'].min():,.0f}")
                st.write(f"• Total Volume: {df['Volume'].sum():,.0f}")

            # Detailed statistics
            st.subheader("Detailed Statistics")
            st.dataframe(df.describe())

    except Exception as e:
        st.error(f"Error loading or displaying data: {e}")


# ==========================================
# MAIN EXECUTION
# ==========================================

st.title("📊 Real Market Data Loader")
st.markdown(
    "Download and manage real market data from Binance for backtesting strategies"
)

# Check if Binance library is available
if not BINANCE_AVAILABLE:
    st.error(
        "⚠️ Binance library not installed. Please install with: `pip install python-binance`"
    )
    st.info("You can still view and manage previously downloaded data files.")

# Create tabs for different functions
tab1, tab2, tab3 = st.tabs(["📥 Download Data", "📁 Manage Data", "📈 Preview Data"])

with tab1:
    show_download_section()

with tab2:
    show_data_management_section()

with tab3:
    show_data_preview_section()
