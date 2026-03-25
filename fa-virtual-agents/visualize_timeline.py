#!/usr/bin/env python3
"""
Timeline visualization showing uptime (blue) and outage periods (red)
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import numpy as np

# Read the CSV files to get full time range
print("Loading data...")
meteo_data = pd.read_csv('query_meteo_full.csv', skiprows=3, low_memory=False)
meteo_data['_time'] = pd.to_datetime(meteo_data['_time'], format='mixed', errors='coerce')
meteo_data = meteo_data.dropna(subset=['_time']).sort_values('_time')

soil_data = pd.read_csv('query_soil_data.csv', skiprows=3, low_memory=False)
soil_data['_time'] = pd.to_datetime(soil_data['_time'], format='mixed', errors='coerce')
soil_data = soil_data.dropna(subset=['_time']).sort_values('_time')

# Read outage data
meteo_outages = pd.read_csv('meteo_outages.csv', parse_dates=['outage_start', 'outage_end'])
soil_outages = pd.read_csv('soil_outages.csv', parse_dates=['outage_start', 'outage_end'])

print("Creating timeline visualization...")

# Create figure
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))

# Function to create timeline
def plot_timeline(ax, data, outages, title, color_uptime='#3498db', color_outage='#e74c3c'):
    # Get time range
    start_time = data['_time'].min()
    end_time = data['_time'].max()
    
    # Create base timeline (uptime = 1, shown as blue horizontal line)
    ax.axhline(y=1, color=color_uptime, linewidth=8, label='Uptime', alpha=0.8)
    
    # Mark outage periods as red segments
    for idx, outage in outages.iterrows():
        ax.axhspan(0.95, 1.05, 
                   xmin=(outage['outage_start'] - start_time).total_seconds() / (end_time - start_time).total_seconds(),
                   xmax=(outage['outage_end'] - start_time).total_seconds() / (end_time - start_time).total_seconds(),
                   color=color_outage, alpha=0.9, zorder=10)
    
    # Formatting
    ax.set_xlim(start_time, end_time)
    ax.set_ylim(0.9, 1.1)
    ax.set_ylabel('')
    ax.set_yticks([])
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Format x-axis
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_minor_locator(mdates.DayLocator(interval=7))
    
    # Add legend
    uptime_patch = mpatches.Patch(color=color_uptime, label='Uptime', alpha=0.8)
    outage_patch = mpatches.Patch(color=color_outage, label='Outage', alpha=0.9)
    ax.legend(handles=[uptime_patch, outage_patch], loc='upper right', framealpha=0.9)
    
    # Add statistics text
    total_duration = end_time - start_time
    # Convert outage_duration back to timedelta if it's loaded as string
    total_outage = pd.to_timedelta(outages['outage_duration']).sum()
    uptime_pct = 100 - (total_outage.total_seconds() / total_duration.total_seconds() * 100)
    stats_text = f'Uptime: {uptime_pct:.2f}%\nOutages: {len(outages)}\nPeriod: {total_duration.days} days'
    ax.text(0.02, 0.5, stats_text, transform=ax.transAxes, 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            verticalalignment='center', fontsize=10)

# Plot meteorological station timeline
plot_timeline(ax1, meteo_data, meteo_outages, 
              'Meteorological Station Timeline',
              color_uptime='#3498db', color_outage='#e74c3c')
ax1.set_xlabel('')

# Plot soil sensors timeline
plot_timeline(ax2, soil_data, soil_outages, 
              'Soil Sensors Timeline',
              color_uptime='#2ecc71', color_outage='#e74c3c')
ax2.set_xlabel('Date', fontsize=12)

plt.tight_layout()
plt.savefig('timeline_visualization.png', dpi=150, bbox_inches='tight')
print("✓ Timeline visualization saved to: timeline_visualization.png")

# Show summary
print("\n" + "="*60)
print("TIMELINE SUMMARY")
print("="*60)

meteo_start = meteo_data['_time'].min()
meteo_end = meteo_data['_time'].max()
meteo_duration = meteo_end - meteo_start

soil_start = soil_data['_time'].min()
soil_end = soil_data['_time'].max()
soil_duration = soil_end - soil_start

print(f"\nMeteo Station:")
print(f"  Period: {meteo_start.date()} to {meteo_end.date()}")
print(f"  Duration: {meteo_duration.days} days")
print(f"  Outages: {len(meteo_outages)} (shown in red)")

print(f"\nSoil Sensors:")
print(f"  Period: {soil_start.date()} to {soil_end.date()}")
print(f"  Duration: {soil_duration.days} days")
print(f"  Outages: {len(soil_outages)} (shown in red)")
