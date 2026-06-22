import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

# Set style for professional and creative look
plt.style.use('seaborn-v0_8-muted')
sns.set_context("talk")

def generate_aura_data(n_neighborhoods=50):
    np.random.seed(42)
    neighborhoods = [f"District {i+1}" for i in range(n_neighborhoods)]
    
    # Simulating sensory and social data
    data = {
        'Neighborhood': neighborhoods,
        'Natural_Sound_Ratio': np.random.uniform(0.1, 0.8, n_neighborhoods),
        'Mechanical_Sound_Ratio': np.random.uniform(0.2, 0.9, n_neighborhoods),
        'Fractal_Complexity': np.random.uniform(1.1, 1.9, n_neighborhoods),
        'Visual_Warmth': np.random.uniform(20, 80, n_neighborhoods),
        'Social_Sentiment': np.random.uniform(-0.5, 0.9, n_neighborhoods),
        'Green_Space_Density': np.random.uniform(5, 40, n_neighborhoods),
        'Economic_Vitality': np.random.uniform(30, 100, n_neighborhoods)
    }
    
    df = pd.DataFrame(data)
    
    # Create derived "Aura Vector" components
    # Aura Score = (Natural/Mechanical) * Fractal * Sentiment
    df['Aura_Score'] = (df['Natural_Sound_Ratio'] / df['Mechanical_Sound_Ratio']) * \
                       df['Fractal_Complexity'] * (df['Social_Sentiment'] + 1)
    
    return df

def perform_analysis(df):
    # 1. Normalization for Clustering
    features = ['Natural_Sound_Ratio', 'Fractal_Complexity', 'Visual_Warmth', 'Social_Sentiment']
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(df[features])
    
    # 2. Unsupervised Clustering (Atmospheric Archetypes)
    kmeans = KMeans(n_clusters=4, random_state=42)
    df['Archetype'] = kmeans.fit_predict(scaled_features)
    
    archetype_map = {
        0: "The Serene Sanctuary",
        1: "The Electric Hub",
        2: "The Industrial Echo",
        3: "The Balanced Commons"
    }
    df['Archetype_Name'] = df['Archetype'].map(archetype_map)
    
    return df

def create_visualizations(df):
    # Visualization 1: The Aura Heatmap (Correlation)
    plt.figure(figsize=(12, 8))
    corr = df.drop(['Neighborhood', 'Archetype', 'Archetype_Name'], axis=1).corr()
    sns.heatmap(corr, annot=True, cmap='RdYlGn', fmt=".2f")
    plt.title("The Interconnectivity of Urban Vibe Dimensions")
    plt.tight_layout()
    plt.savefig('/home/ubuntu/creative_ds_project/aura_correlation.png')
    plt.close()

    # Visualization 2: Archetype Distribution
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='Fractal_Complexity', y='Aura_Score', 
                    hue='Archetype_Name', size='Green_Space_Density', 
                    sizes=(50, 500), alpha=0.7, palette='viridis')
    plt.title("Neighborhood Archetypes: Complexity vs. Aura")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('/home/ubuntu/creative_ds_project/archetype_scatter.png')
    plt.close()

    # Visualization 3: The Vibe Radar (for a sample neighborhood)
    sample_neighborhood = df.iloc[0]
    labels=np.array(['Natural Sound', 'Fractal Comp.', 'Visual Warmth', 'Sentiment', 'Green Space'])
    stats=sample_neighborhood[['Natural_Sound_Ratio', 'Fractal_Complexity', 'Visual_Warmth', 'Social_Sentiment', 'Green_Space_Density']].values
    
    # Normalize stats for radar chart
    stats_norm = (stats - stats.min()) / (stats.max() - stats.min())
    
    angles=np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    stats_norm=np.concatenate((stats_norm,[stats_norm[0]]))
    angles=np.concatenate((angles,[angles[0]]))

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.fill(angles, stats_norm, color='teal', alpha=0.25)
    ax.plot(angles, stats_norm, color='teal', linewidth=2)
    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    plt.title(f"Aura Profile: {sample_neighborhood['Neighborhood']}")
    plt.tight_layout()
    plt.savefig('/home/ubuntu/creative_ds_project/vibe_radar.png')
    plt.close()

if __name__ == "__main__":
    df = generate_aura_data()
    df = perform_analysis(df)
    create_visualizations(df)
    df.to_csv('/home/ubuntu/creative_ds_project/processed_aura_data.csv', index=False)
    print("Analysis complete. Visualizations and data saved.")
