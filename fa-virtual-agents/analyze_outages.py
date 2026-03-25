#!/usr/bin/env python3
"""
Analyze time series data for outages and calculate reachability statistics.
This script processes large CSV files with time series data to detect gaps/outages
due to power or connectivity issues.
"""

import pandas as pd
import numpy as np
from datetime import timedelta
import sys
from pathlib import Path


def parse_influxdb_csv(filepath, sample_size=None):
    """
    Parse InfluxDB CSV export format
    
    Args:
        filepath: Path to CSV file
        sample_size: If provided, only read this many rows (for testing)
    
    Returns:
        DataFrame with parsed timestamps
    """
    print(f"Loading {filepath}...")
    
    # Skip the first 3 metadata rows (#group, #datatype, #default)
    df = pd.read_csv(
        filepath, 
        skiprows=3,
        nrows=sample_size,
        low_memory=False  # Handle mixed types
    )
    
    # Convert _time column to datetime with mixed format handling
    df['_time'] = pd.to_datetime(df['_time'], format='mixed', errors='coerce')
    
    # Remove any rows with invalid timestamps
    initial_count = len(df)
    df = df.dropna(subset=['_time'])
    dropped = initial_count - len(df)
    if dropped > 0:
        print(f"  Dropped {dropped} rows with invalid timestamps")
    
    # Sort by time to ensure chronological order
    df = df.sort_values('_time').reset_index(drop=True)
    
    print(f"  Loaded {len(df):,} records")
    print(f"  Time range: {df['_time'].min()} to {df['_time'].max()}")
    
    return df


def detect_outages(df, expected_interval_minutes=1, gap_multiplier=3):
    """
    Detect outages in time series data
    
    Args:
        df: DataFrame with _time column
        expected_interval_minutes: Expected interval between measurements in minutes
        gap_multiplier: Multiplier for expected interval to consider as outage
    
    Returns:
        DataFrame with outage information
    """
    print("\nDetecting outages...")
    
    # Calculate time differences between consecutive records
    df['time_diff'] = df['_time'].diff()
    
    # Define gap threshold (e.g., 3x expected interval)
    gap_threshold = timedelta(minutes=expected_interval_minutes * gap_multiplier)
    
    # Find gaps that exceed the threshold
    outages = df[df['time_diff'] > gap_threshold].copy()
    
    if len(outages) > 0:
        outages['outage_start'] = outages['_time'] - outages['time_diff']
        outages['outage_end'] = outages['_time']
        outages['outage_duration'] = outages['time_diff']
        
        # Select relevant columns
        outage_df = outages[['outage_start', 'outage_end', 'outage_duration']].reset_index(drop=True)
    else:
        # No outages detected
        outage_df = pd.DataFrame(columns=['outage_start', 'outage_end', 'outage_duration'])
    
    return outage_df


def calculate_statistics(df, outage_df):
    """
    Calculate uptime/reachability statistics
    
    Args:
        df: Original DataFrame
        outage_df: DataFrame with outage information
    
    Returns:
        Dictionary with statistics
    """
    print("\nCalculating statistics...")
    
    # Total time period
    start_time = df['_time'].min()
    end_time = df['_time'].max()
    total_period = end_time - start_time
    
    # Total outage duration
    if len(outage_df) > 0:
        total_outage_duration = outage_df['outage_duration'].sum()
        avg_outage_duration = outage_df['outage_duration'].mean()
        max_outage_duration = outage_df['outage_duration'].max()
        min_outage_duration = outage_df['outage_duration'].min()
        median_outage_duration = outage_df['outage_duration'].median()
    else:
        total_outage_duration = timedelta(0)
        avg_outage_duration = timedelta(0)
        max_outage_duration = timedelta(0)
        min_outage_duration = timedelta(0)
        median_outage_duration = timedelta(0)
    
    # Uptime duration
    uptime_duration = total_period - total_outage_duration
    
    # Calculate percentages
    uptime_percentage = (uptime_duration.total_seconds() / total_period.total_seconds()) * 100
    downtime_percentage = 100 - uptime_percentage
    
    stats = {
        'total_records': len(df),
        'start_time': start_time,
        'end_time': end_time,
        'total_period': total_period,
        'total_outages': len(outage_df),
        'total_outage_duration': total_outage_duration,
        'total_uptime_duration': uptime_duration,
        'uptime_percentage': uptime_percentage,
        'downtime_percentage': downtime_percentage,
        'avg_outage_duration': avg_outage_duration,
        'max_outage_duration': max_outage_duration,
        'min_outage_duration': min_outage_duration,
        'median_outage_duration': median_outage_duration,
    }
    
    return stats


def print_statistics(stats, filename):
    """
    Print statistics in a readable format
    """
    print(f"\n{'=' * 80}")
    print(f"STATISTICS FOR: {filename}")
    print(f"{'=' * 80}")
    
    print(f"\n📊 OVERVIEW:")
    print(f"  Total records: {stats['total_records']:,}")
    print(f"  Time period: {stats['start_time']} to {stats['end_time']}")
    print(f"  Total duration: {stats['total_period']}")
    
    print(f"\n⚡ REACHABILITY:")
    print(f"  Uptime: {stats['uptime_percentage']:.2f}% ({stats['total_uptime_duration']})")
    print(f"  Downtime: {stats['downtime_percentage']:.2f}% ({stats['total_outage_duration']})")
    
    print(f"\n🔴 OUTAGES:")
    print(f"  Total outages detected: {stats['total_outages']}")
    
    if stats['total_outages'] > 0:
        print(f"  Average outage duration: {stats['avg_outage_duration']}")
        print(f"  Median outage duration: {stats['median_outage_duration']}")
        print(f"  Minimum outage duration: {stats['min_outage_duration']}")
        print(f"  Maximum outage duration: {stats['max_outage_duration']}")
    
    print(f"{'=' * 80}\n")


def save_outage_report(outage_df, stats, output_file):
    """
    Save detailed outage report to CSV
    """
    if len(outage_df) > 0:
        # Convert timedelta to human-readable format
        outage_df_export = outage_df.copy()
        outage_df_export['duration_hours'] = outage_df['outage_duration'].dt.total_seconds() / 3600
        outage_df_export['duration_minutes'] = outage_df['outage_duration'].dt.total_seconds() / 60
        
        outage_df_export.to_csv(output_file, index=False)
        print(f"✓ Detailed outage report saved to: {output_file}")
    else:
        print(f"✓ No outages to report - perfect uptime!")


def main():
    # File paths
    meteo_file = Path("query_meteo_full.csv")
    soil_file = Path("query_soil_data.csv")
    
    # Check if files exist
    if not meteo_file.exists():
        print(f"Error: {meteo_file} not found!")
        sys.exit(1)
    
    if not soil_file.exists():
        print(f"Error: {soil_file} not found!")
        sys.exit(1)
    
    # Process meteo data
    print("\n" + "="*80)
    print("PROCESSING METEOROLOGICAL DATA")
    print("="*80)
    
    meteo_df = parse_influxdb_csv(meteo_file)
    meteo_outages = detect_outages(meteo_df, expected_interval_minutes=0.3, gap_multiplier=5)
    meteo_stats = calculate_statistics(meteo_df, meteo_outages)
    print_statistics(meteo_stats, "query_meteo_full.csv")
    save_outage_report(meteo_outages, meteo_stats, "meteo_outages.csv")
    
    # Process soil data
    print("\n" + "="*80)
    print("PROCESSING SOIL DATA")
    print("="*80)
    
    soil_df = parse_influxdb_csv(soil_file)
    soil_outages = detect_outages(soil_df, expected_interval_minutes=0.5, gap_multiplier=5)
    soil_stats = calculate_statistics(soil_df, soil_outages)
    print_statistics(soil_stats, "query_soil_data.csv")
    save_outage_report(soil_outages, soil_stats, "soil_outages.csv")
    
    # Create summary report
    print("\n" + "="*80)
    print("SUMMARY REPORT")
    print("="*80)
    
    summary = f"""
UPTIME SUMMARY
==============

Meteorological Station:
  - Uptime: {meteo_stats['uptime_percentage']:.2f}%
  - Total outages: {meteo_stats['total_outages']}
  - Total downtime: {meteo_stats['total_outage_duration']}

Soil Sensors:
  - Uptime: {soil_stats['uptime_percentage']:.2f}%
  - Total outages: {soil_stats['total_outages']}
  - Total downtime: {soil_stats['total_outage_duration']}
"""
    
    print(summary)
    
    # Save summary to file
    with open('uptime_summary.txt', 'w') as f:
        f.write(summary)
    
    print("✓ Summary saved to: uptime_summary.txt")
    

if __name__ == "__main__":
    main()
