#!/usr/bin/env python3
"""
Timeline visualization with separate graphs for each sensor system
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches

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

print("Creating timeline visualizations...")

# Function to create individual timeline
def create_timeline(data, outages, title, filename, color_uptime='#3498db', color_outage='#e74c3c'):
    # Create figure with two subplots: timeline on top, stats table below
    fig = plt.figure(figsize=(18, 8))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.3)
    ax_timeline = fig.add_subplot(gs[0])
    ax_stats = fig.add_subplot(gs[1])
    
    # Get time range
    start_time = data['_time'].min()
    end_time = data['_time'].max()
    
    # Create base timeline (uptime = 1, shown as horizontal line)
    ax_timeline.axhline(y=1, color=color_uptime, linewidth=12, label='Uptime', alpha=0.8)
    
    # The x axis shows one extra day on each side; axhspan's xmin/xmax are
    # fractions of that whole axis, not of the data range.
    x_left = start_time - pd.Timedelta(days=1)
    x_right = end_time + pd.Timedelta(days=1)

    # Mark outage periods as red segments
    for idx, outage in outages.iterrows():
        ax_timeline.axhspan(0.92, 1.08,
                   xmin=(outage['outage_start'] - x_left).total_seconds() / (x_right - x_left).total_seconds(),
                   xmax=(outage['outage_end'] - x_left).total_seconds() / (x_right - x_left).total_seconds(),
                   color=color_outage, alpha=0.9, zorder=10)

    # Formatting timeline
    ax_timeline.set_xlim(x_left, x_right)
    ax_timeline.set_ylim(0.85, 1.15)
    ax_timeline.set_ylabel('')
    ax_timeline.set_yticks([])
    ax_timeline.set_title(title, fontsize=16, fontweight='bold', pad=25)
    ax_timeline.grid(axis='x', alpha=0.3, linestyle='--')
    ax_timeline.set_xlabel('Date', fontsize=13, fontweight='bold')
    
    # Format x-axis
    ax_timeline.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%Y'))
    ax_timeline.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax_timeline.xaxis.set_minor_locator(mdates.DayLocator(interval=7))
    
    # Add legend
    uptime_patch = mpatches.Patch(color=color_uptime, label='Uptime (Normal Operation)', alpha=0.8)
    outage_patch = mpatches.Patch(color=color_outage, label='Outage (Data Loss)', alpha=0.9)
    ax_timeline.legend(handles=[uptime_patch, outage_patch], loc='upper right', 
              framealpha=0.95, fontsize=11, edgecolor='black')
    
    # Calculate detailed statistics
    total_duration = end_time - start_time
    total_outage = pd.to_timedelta(outages['outage_duration']).sum()
    uptime_pct = 100 - (total_outage.total_seconds() / total_duration.total_seconds() * 100)
    downtime_pct = 100 - uptime_pct
    
    avg_outage = pd.to_timedelta(outages['duration_hours'].mean(), unit='hours')
    max_outage = pd.to_timedelta(outages['duration_hours'].max(), unit='hours')
    min_outage = pd.to_timedelta(outages['duration_hours'].min(), unit='hours')
    median_outage = pd.to_timedelta(outages['duration_hours'].median(), unit='hours')
    
    # Format durations nicely
    def format_duration(td):
        days = td.days
        hours = td.seconds // 3600
        minutes = (td.seconds % 3600) // 60
        if days > 0:
            return f"{days}d {hours}h {minutes}m"
        elif hours > 0:
            return f"{hours}h {minutes}m"
        else:
            return f"{minutes}m"
    
    # Create statistics table
    ax_stats.axis('off')
    
    # Statistics data
    stats_data = [
        ['Monitoring Period', 'Availability', 'Outage Statistics'],
        ['', '', ''],
        [f"Start: {start_time.date()}", f"Uptime: {uptime_pct:.2f}%", f"Total Outages: {len(outages)}"],
        [f"End: {end_time.date()}", f"Downtime: {downtime_pct:.2f}%", f"Avg Duration: {format_duration(avg_outage)}"],
        [f"Duration: {total_duration.days} days", f"Uptime Hours: {(total_duration - total_outage).days}d {((total_duration - total_outage).seconds//3600)}h", f"Median Duration: {format_duration(median_outage)}"],
        [f"Total Records: {len(data):,}", f"Downtime: {format_duration(total_outage)}", f"Max Outage: {format_duration(max_outage)}"],
        ['', '', f"Min Outage: {format_duration(min_outage)}"],
        ['', '', f"Frequency: {len(outages)/total_duration.days:.2f} outages/day"],
    ]
    
    # Create table
    table = ax_stats.table(cellText=stats_data, cellLoc='left', loc='center',
                          colWidths=[0.33, 0.33, 0.34],
                          bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    
    # Style the table
    for i in range(len(stats_data)):
        for j in range(3):
            cell = table[(i, j)]
            if i == 0:  # Header row
                cell.set_facecolor('#4a90e2')
                cell.set_text_props(weight='bold', color='white', fontsize=11)
            elif i == 1:  # Empty separator row
                cell.set_facecolor('#f0f0f0')
                cell.set_height(0.05)
            else:
                if i % 2 == 0:
                    cell.set_facecolor('#f9f9f9')
                else:
                    cell.set_facecolor('white')
                cell.set_edgecolor('#cccccc')
            cell.set_linewidth(1)
    
    # Add caption below the graph
    caption_text = f"Figure: Timeline visualization showing {len(data):,} data points collected over {total_duration.days} days. "
    caption_text += f"Blue line represents operational uptime ({uptime_pct:.1f}%), red segments indicate {len(outages)} detected outages "
    caption_text += f"totaling {format_duration(total_outage)} of downtime."
    
    fig.text(0.5, 0.02, caption_text, ha='center', fontsize=10, 
             style='italic', wrap=True, color='#333333')
    
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

# Create meteorological station timeline
create_timeline(meteo_data, meteo_outages, 
                'Meteorological Station (Acurite-5n1) Data Availability Timeline',
                'timeline_meteo.png',
                color_uptime='#3498db', color_outage='#e74c3c')

# Create soil sensors timeline
create_timeline(soil_data, soil_outages, 
                'Soil Sensors (EC Measurements) Data Availability Timeline',
                'timeline_soil.png',
                color_uptime='#2ecc71', color_outage='#e74c3c')

print("\n" + "="*60)
print("TIMELINE GENERATION COMPLETE")
print("="*60)
print("\nCreated files:")
print("  - timeline_meteo.png : Meteorological station timeline")
print("  - timeline_soil.png  : Soil sensors timeline")
print("\nEach graph includes:")
print("  • Complete monitoring period with date range")
print("  • Blue line for uptime, red overlays for outages")
print("  • Detailed statistics panel")
print("  • Descriptive caption")
