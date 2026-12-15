#!/usr/bin/env python3
"""
Quick visualization script to show outage frequency over time
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

# Read outage data
meteo_df = pd.read_csv('meteo_outages.csv', parse_dates=['outage_start', 'outage_end'])
soil_df = pd.read_csv('soil_outages.csv', parse_dates=['outage_start', 'outage_end'])

# Create visualization
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: Outage duration over time - Meteo
ax1.barh(range(len(meteo_df)), meteo_df['duration_hours'] / 24,  # date axis unit is days
         left=meteo_df['outage_start'],
         color='#ff6b6b', alpha=0.7, edgecolor='darkred', linewidth=1.5)
ax1.set_xlabel('Date', fontsize=12)
ax1.set_ylabel('Outage Index', fontsize=12)
ax1.set_title('Meteorological Station Outages (97.81% Uptime)', fontsize=14, fontweight='bold')
ax1.grid(axis='x', alpha=0.3)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax1.xaxis.set_minor_locator(mdates.DayLocator(interval=7))
# Set x-axis limits to show full monitoring period from first outage to end
ax1.set_xlim(left=meteo_df['outage_start'].min() - pd.Timedelta(days=2),
             right=meteo_df['outage_end'].max() + pd.Timedelta(days=2))
ax1.text(0.02, 0.95, f'Total: 22 outages\nMax: {meteo_df["duration_hours"].max():.1f} hours', 
         transform=ax1.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 2: Outage duration over time - Soil
ax2.barh(range(len(soil_df)), soil_df['duration_hours'] / 24,  # date axis unit is days
         left=soil_df['outage_start'],
         color='#4ecdc4', alpha=0.7, edgecolor='darkblue', linewidth=1.5)
ax2.set_xlabel('Date', fontsize=12)
ax2.set_ylabel('Outage Index', fontsize=12)
ax2.set_title('Soil Sensors Outages (86.66% Uptime)', fontsize=14, fontweight='bold')
ax2.grid(axis='x', alpha=0.3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax2.xaxis.set_minor_locator(mdates.DayLocator(interval=7))
# Set x-axis limits to show full monitoring period from first outage to end
ax2.set_xlim(left=soil_df['outage_start'].min() - pd.Timedelta(days=2),
             right=soil_df['outage_end'].max() + pd.Timedelta(days=2))
ax2.text(0.02, 0.95, f'Total: 44 outages\nMax: {soil_df["duration_hours"].max():.1f} hours', 
         transform=ax2.transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

plt.tight_layout()
plt.savefig('outage_timeline.png', dpi=150, bbox_inches='tight')
print("✓ Visualization saved to: outage_timeline.png")

# Summary stats
print("\n" + "="*60)
print("QUICK STATISTICS")
print("="*60)
print("\nMeteo Station:")
print(f"  - Average outage: {meteo_df['duration_hours'].mean():.2f} hours")
print(f"  - Total downtime: {meteo_df['duration_hours'].sum():.2f} hours")
print(f"  - Outages > 1 day: {len(meteo_df[meteo_df['duration_hours'] > 24])}")

print("\nSoil Sensors:")
print(f"  - Average outage: {soil_df['duration_hours'].mean():.2f} hours")
print(f"  - Total downtime: {soil_df['duration_hours'].sum():.2f} hours")
print(f"  - Outages > 1 day: {len(soil_df[soil_df['duration_hours'] > 24])}")
