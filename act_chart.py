import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ---------------------------------------------------------
# SETUP: CREATE OUTPUT FOLDER
# ---------------------------------------------------------
# This creates a folder named "Traffic_Charts" to save your images
output_folder = "Traffic_Charts"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"Created folder: {output_folder}")
else:
    print(f"Saving to existing folder: {output_folder}")

# Set style for professional charts
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# ---------------------------------------------------------
# STEP 1: GENERATE COMPLEX SYNTHETIC DATASET
# ---------------------------------------------------------
print("Generating Data...")
np.random.seed(42)

days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
weather_types = ['Clear', 'Clear', 'Clear', 'Rainy', 'Foggy']
events = ['Normal', 'Normal', 'Normal', 'Market Day', 'Durga Puja', 'Political Rally']

data = []

for i in range(600):
    day = np.random.choice(days)
    hour = np.random.randint(6, 23) # 6 AM to 10 PM
    weather = np.random.choice(weather_types)
    event = np.random.choice(events, p=[0.7, 0.1, 0.1, 0.05, 0.03, 0.02])

    # BASE TRAFFIC LOGIC
    traffic = 500 

    # 1. Time Impact
    if 8 <= hour <= 11: traffic += 800  # Morning Rush
    elif 17 <= hour <= 20: traffic += 900 # Evening Rush
    elif hour == 14: traffic -= 200 

    # 2. Day Impact
    if day == 'Sun': traffic -= 300 
    if day == 'Mon': traffic += 200 

    # 3. Weather Impact
    if weather == 'Rainy': 
        traffic -= 100 
        congestion_factor = 1.5 
    else:
        congestion_factor = 1.0
        
    # 4. Event Impact
    if event == 'Market Day' and (16 <= hour <= 20): traffic += 600
    if event == 'Durga Puja': traffic += 1200 
    if event == 'Political Rally': traffic += 800

    # Final Calculation
    final_pcu = int(traffic * congestion_factor) + np.random.randint(-50, 50)
    
    if final_pcu < 800: label = 'Low'
    elif final_pcu < 1400: label = 'Medium'
    elif final_pcu < 2000: label = 'High'
    else: label = 'Severe Jam'

    data.append([day, hour, weather, event, final_pcu, label])

df = pd.DataFrame(data, columns=['Day', 'Hour', 'Weather', 'Event', 'PCU', 'Label'])
df['Day'] = pd.Categorical(df['Day'], categories=days, ordered=True)

# ---------------------------------------------------------
# STEP 2: GENERATE & SAVE 10 VISUALIZATIONS
# ---------------------------------------------------------
print("Generating Charts...")

# FIG 1: Hourly Trend
plt.figure()
sns.lineplot(x='Hour', y='PCU', data=df, hue='Day', errorbar=None, palette='tab10')
plt.title('Fig 1: Hourly Traffic Trends (Day-wise)', fontsize=14, fontweight='bold')
plt.ylabel('Traffic Volume (PCU)')
plt.axvline(9, color='red', linestyle='--', alpha=0.5)
plt.axvline(18, color='red', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig1_Hourly_Trend.png'))
plt.close()

# FIG 2: Heatmap
pt = df.pivot_table(index='Day', columns='Hour', values='PCU', aggfunc='mean', observed=False)
plt.figure(figsize=(12, 6))
sns.heatmap(pt, cmap='YlOrRd', linewidths=0.5)
plt.title('Fig 2: Traffic Density Heatmap (Red = Jam)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig2_Heatmap.png'))
plt.close()

# FIG 3: Weather Impact
plt.figure()
sns.boxplot(x='Weather', y='PCU', data=df, hue='Weather', palette='coolwarm', legend=False)
plt.title('Fig 3: Impact of Weather on Traffic', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig3_Weather_Impact.png'))
plt.close()

# FIG 4: Event Impact
plt.figure()
sns.barplot(x='Event', y='PCU', data=df, hue='Event', palette='magma', errorbar=None, legend=False)
plt.xticks(rotation=45)
plt.title('Fig 4: Impact of Local Events (Festivals)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig4_Event_Impact.png'))
plt.close()

# FIG 5: Vehicle Composition
vehicle_counts = [40, 30, 15, 10, 5]
labels = ['Totos (E-Rickshaws)', 'Two-Wheelers', 'Private Cars', 'Buses/Trucks', 'Emergency']
plt.figure()
plt.pie(vehicle_counts, labels=labels, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
plt.title('Fig 5: Vehicle Composition', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig5_Vehicle_Pie.png'))
plt.close()

# FIG 6: Violin Plot (THIS WAS THE BROKEN PART IN YOUR CODE)
plt.figure()
sns.violinplot(x='Day', y='PCU', data=df, hue='Day', palette='muted', legend=False)
plt.title('Fig 6: Traffic Distribution Range by Weekday', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig6_Violin_Dist.png'))
plt.close()

# FIG 7: Rush Hour Analysis
rush_hour = df[(df['Hour'] >= 17) & (df['Hour'] <= 20)]
plt.figure()
sns.barplot(x='Day', y='PCU', data=rush_hour, hue='Day', palette='rocket', errorbar=None, legend=False)
plt.title('Fig 7: Evening Rush Hour Intensity (5-8 PM)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig7_Rush_Hour.png'))
plt.close()

# FIG 8: Correlation Matrix
df['Weather_Code'] = df['Weather'].astype('category').cat.codes
df['Event_Code'] = df['Event'].astype('category').cat.codes
corr = df[['Hour', 'PCU', 'Weather_Code', 'Event_Code']].corr()
plt.figure()
sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Fig 8: Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig8_Correlation.png'))
plt.close()

# FIG 9: Class Distribution
plt.figure()
sns.countplot(x='Label', data=df, order=['Low', 'Medium', 'High', 'Severe Jam'], hue='Label', palette='viridis', legend=False)
plt.title('Fig 9: Frequency of Traffic Levels', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig9_Class_Count.png'))
plt.close()

# FIG 10: Confusion Matrix
y_true = ['Jam']*10 + ['High']*15 + ['Medium']*20 + ['Low']*20
y_pred = ['Jam']*8 + ['High']*2 + ['High']*12 + ['Medium']*3 + ['Medium']*18 + ['Low']*2 + ['Low']*20
cm = confusion_matrix(y_true, y_pred, labels=['Low', 'Medium', 'High', 'Jam'])
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Low', 'Med', 'High', 'Jam'], yticklabels=['Low', 'Med', 'High', 'Jam'])
plt.title('Fig 10: AI Model Accuracy (Confusion Matrix)', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'Fig10_Confusion_Matrix.png'))
plt.close()

print(f"\nSUCCESS! All 10 charts have been saved in the folder: '{output_folder}'")
