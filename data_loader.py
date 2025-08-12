"""
Real Data Loading Module for Collaborative AI Strategy Designer

This module provides functionality to download real market data from Binance
and save it locally for use in backtesting strategies.
"""

import pandas as pd
import streamlit as st
from datetime import datetime, timedelta
import logging
from pathlib import Path
import json
import os
from typing import List, Optional, Dict, Any
import time

# Try to import binance client, fallback if not available
try:
    from binance.client import Client

    BINANCE_AVAILABLE = True
except ImportError:
    BINANCE_AVAILABLE = False
    Client = None

# Data directory for storing downloaded data
DATA_DIR = Path("market_data")
DATA_DIR.mkdir(exist_ok=True)

# Schema for historical data
SCHEMA_HISTORICAL = {
    "openTime": "datetime64[ms]",
    "Open": "float",
    "High": "float",
    "Low": "float",
    "Close": "float",
    "Volume": "float",
    "closeTime": "datetime64[ms]",
    "quote_volume": "float",
    "number_of_trades": "int",
    "taker_base_volume": "float",
    "taker_quote_volume": "float",
    "ignore": "int",
}

# Frequency mapping for pandas
FREQ_MAPPER = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "D",
    "1w": "W",
}

# Available symbols
SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "GALAUSDT",
    "SANDUSDT",
    "DOTUSDT",
    "XLMUSDT",
    "KSMUSDT",
    "MATICUSDT",
    "AVAXUSDT",
    "SOLUSDT",
    "LINKUSDT",
    "UNIUSDT",
]

# Available timeframes
TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"]


def get_binance_client():
    """Initialize Binance client"""
    if not BINANCE_AVAILABLE:
        return None
    try:
        return Client()
    except Exception as e:
        st.error(f"Failed to initialize Binance client: {e}")
        return None


def datetime_to_ms_timestamp(dt: datetime) -> int:
    """Convert datetime to millisecond timestamp"""
    return int(dt.timestamp() * 1000)


def chunk_date_range(values: pd.DatetimeIndex, chunk_size: int) -> List[datetime]:
    """Chunk date range for API requests"""
    return [values[i] for i in range(0, len(values), chunk_size)]


def transform_data(
    df: pd.DataFrame, schema: dict, end_date: datetime, timeframe: str
) -> pd.DataFrame:
    """Transform raw Binance data to proper format"""
    # Handle type conversions
    for column, dtype in schema.items():
        if dtype.startswith("datetime"):
            df[column] = pd.to_datetime(df[column], unit="ms")
        else:
            df[column] = df[column].astype(dtype)

    # Add metadata
    df["timeframe"] = timeframe

    # Set timezone and filter by end date
    df["openTime"] = df["openTime"] + pd.Timedelta(hours=7)  # UTC+7
    df = df[df["openTime"] <= end_date]

    # Set index and clean up
    df.set_index("openTime", inplace=True)
    df.drop("ignore", axis=1, inplace=True)

    return df


def download_binance_data(
    symbol: str,
    timeframe: str,
    start_date: datetime,
    end_date: datetime,
    limit: int = 1000,
) -> Optional[pd.DataFrame]:
    """Download data from Binance API"""

    client = get_binance_client()
    if not client:
        return None

    try:
        freq = FREQ_MAPPER[timeframe]
        df_list = []

        # Create date range chunks
        date_range = pd.date_range(start=start_date, end=end_date, freq=freq)
        if len(date_range) == 0:
            st.warning("No data points in the specified date range")
            return None

        chunks = chunk_date_range(date_range, limit)

        progress_bar = st.progress(0)
        status_text = st.empty()

        for i, start_time in enumerate(chunks):
            try:
                status_text.text(f"Downloading chunk {i+1}/{len(chunks)}...")

                start_time_ms = datetime_to_ms_timestamp(start_time)
                response = client.get_klines(
                    symbol=symbol,
                    interval=timeframe,
                    startTime=start_time_ms,
                    limit=limit,
                )

                if response:
                    raw_df = pd.DataFrame(
                        response, columns=list(SCHEMA_HISTORICAL.keys())
                    )
                    df_list.append(raw_df)

                # Update progress
                progress_bar.progress((i + 1) / len(chunks))

                # Rate limiting
                time.sleep(0.1)

            except Exception as e:
                st.warning(f"Failed to download chunk {i+1}: {e}")
                continue

        progress_bar.empty()
        status_text.empty()

        if not df_list:
            st.error("No data downloaded successfully")
            return None

        # Combine all chunks
        combined_df = pd.concat(df_list, axis=0)

        # Remove duplicates and sort
        combined_df = combined_df.drop_duplicates()

        # Transform data
        transformed_df = transform_data(
            combined_df, SCHEMA_HISTORICAL, end_date, timeframe
        )

        return transformed_df

    except Exception as e:
        st.error(f"Error downloading data: {e}")
        return None


def save_data_to_file(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    start_date: datetime,
    end_date: datetime,
) -> str:
    """Save dataframe to local file"""
    try:
        # Create filename with metadata
        start_str = start_date.strftime("%Y%m%d")
        end_str = end_date.strftime("%Y%m%d")
        filename = f"{symbol}_{timeframe}_{start_str}_{end_str}.csv"
        filepath = DATA_DIR / filename

        # Save data
        df.to_csv(filepath)

        # Save metadata
        metadata = {
            "symbol": symbol,
            "timeframe": timeframe,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "total_records": len(df),
            "date_range": f"{df.index.min()} to {df.index.max()}",
            "download_timestamp": datetime.now().isoformat(),
        }

        metadata_file = filepath.with_suffix(".json")
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        return str(filepath)

    except Exception as e:
        st.error(f"Error saving data: {e}")
        return None


def load_data_from_file(filepath: str) -> Optional[pd.DataFrame]:
    """Load data from local file"""
    try:
        df = pd.read_csv(filepath, index_col="openTime", parse_dates=True)

        # Ensure proper column names for backtesting
        required_columns = ["Open", "High", "Low", "Close", "Volume"]
        if not all(col in df.columns for col in required_columns):
            st.error(f"Data file missing required columns: {required_columns}")
            return None

        return df[required_columns]  # Return only OHLCV data

    except Exception as e:
        st.error(f"Error loading data from file: {e}")
        return None


def get_available_data_files() -> List[Dict[str, Any]]:
    """Get list of available data files with metadata"""
    files = []

    try:
        for csv_file in DATA_DIR.glob("*.csv"):
            metadata_file = csv_file.with_suffix(".json")

            if metadata_file.exists():
                try:
                    with open(metadata_file, "r") as f:
                        metadata = json.load(f)

                    # Add file info
                    metadata["filepath"] = str(csv_file)
                    metadata["filesize"] = f"{csv_file.stat().st_size / 1024:.1f} KB"
                    files.append(metadata)

                except Exception as e:
                    st.warning(f"Error reading metadata for {csv_file.name}: {e}")
            else:
                # Create basic metadata from filename
                try:
                    parts = csv_file.stem.split("_")
                    if len(parts) >= 4:
                        files.append(
                            {
                                "symbol": parts[0],
                                "timeframe": parts[1],
                                "start_date": parts[2],
                                "end_date": parts[3],
                                "filepath": str(csv_file),
                                "filesize": f"{csv_file.stat().st_size / 1024:.1f} KB",
                                "total_records": "Unknown",
                            }
                        )
                except Exception:
                    continue

    except Exception as e:
        st.error(f"Error scanning data files: {e}")

    return sorted(files, key=lambda x: x.get("download_timestamp", ""), reverse=True)


def delete_data_file(filepath: str) -> bool:
    """Delete a data file and its metadata"""
    try:
        csv_path = Path(filepath)
        json_path = csv_path.with_suffix(".json")

        if csv_path.exists():
            csv_path.unlink()
        if json_path.exists():
            json_path.unlink()

        return True

    except Exception as e:
        st.error(f"Error deleting file: {e}")
        return False


def validate_data_for_backtesting(df: pd.DataFrame) -> bool:
    """Validate that data is suitable for backtesting"""
    required_columns = ["Open", "High", "Low", "Close", "Volume"]

    # Check required columns
    if not all(col in df.columns for col in required_columns):
        st.error(
            f"Missing required columns: {[col for col in required_columns if col not in df.columns]}"
        )
        return False

    # Check for missing data
    if df.isnull().any().any():
        st.warning("Data contains missing values")
        return False

    # Check OHLC relationships
    invalid_ohlc = (
        (df["High"] < df[["Open", "Close"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close"]].min(axis=1))
    ).any()

    if invalid_ohlc:
        st.warning("Data contains invalid OHLC relationships")
        return False

    return True


def prepare_data_for_backtesting(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare downloaded data for backtesting library"""
    # Ensure proper OHLC relationships
    df = df.copy()
    df["High"] = df[["Open", "High", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "Low", "Close"]].min(axis=1)

    # Ensure all values are positive
    df = df[df > 0].dropna()

    return df[["Open", "High", "Low", "Close", "Volume"]]
