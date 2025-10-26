import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import shutil
from tqdm import tqdm
import random

# Constants
METADATA_CSV = 'data/isic_2020_import.csv'
IMAGE_DIR = 'data/all_images'
VISUALIZATION_DIR = 'data/visualizations'

def analyze_metadata():
    """Analyze the metadata CSV file"""
    # Check if file exists
    if not os.path.exists(METADATA_CSV):
        print(f"Metadata CSV not found: {METADATA_CSV}")
        return
    
    # Load the CSV
    try:
        meta_df = pd.read_csv(METADATA_CSV, low_memory=False)
        
        print(f"\n----- Metadata Analysis -----")
        print(f"Shape: {meta_df.shape}")
        print(f"Columns: {list(meta_df.columns)}")
        
        # Check metadata columns
        for col in meta_df.columns:
            if meta_df[col].dtype == 'object':
                unique_values = meta_df[col].nunique()
                print(f"\nColumn '{col}': {unique_values} unique values")
                if unique_values < 10:  # Show distribution for columns with few unique values
                    try:
                        counts = meta_df[col].value_counts()
                        print(f"Value distribution:")
                        for val, count in counts.items():
                            print(f"{val}: {count} entries ({count/len(meta_df)*100:.2f}%)")
                    except:
                        print("Error displaying value counts")
        
        return meta_df
            
    except Exception as e:
        print(f"Error analyzing metadata: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def create_sample_visualization(meta_df, max_samples=5):
    """Create a visualization of sample images for each category"""
    # Create the visualization directory
    os.makedirs(VISUALIZATION_DIR, exist_ok=True)
    
    # Get columns that might be useful for categorization
    categorical_cols = ['diagnosis', 'benign_malignant', 'sex', 'anatom_site_general']
    available_cols = [col for col in categorical_cols if col in meta_df.columns]
    
    if not available_cols:
        print("No categorical columns found for visualization")
        return
    
    # For each categorical column, create visualizations
    for col in available_cols:
        print(f"\nProcessing column: {col}")
        
        # Get unique values, excluding NaN
        categories = meta_df[col].dropna().unique()
        
        # For each category, select random samples
        for category in categories:
            print(f"Processing {col}: {category}")
            
            # Get all images for this category
            category_df = meta_df[meta_df[col] == category]
            image_ids = category_df['isic_id'].values
            
            if len(image_ids) == 0:
                print(f"No images found for {col} {category}")
                continue
            
            # Select random samples
            num_samples = min(max_samples, len(image_ids))
            sample_images = random.sample(list(image_ids), num_samples)
            
            # Create a directory for this category
            category_dir = os.path.join(VISUALIZATION_DIR, f"{col}_{str(category)}")
            os.makedirs(category_dir, exist_ok=True)
            
            # Copy the sample images to the category directory
            for img_id in sample_images:
                src_path = os.path.join(IMAGE_DIR, f"{img_id}.jpg")
                dst_path = os.path.join(category_dir, f"{img_id}.jpg")
                
                if os.path.exists(src_path):
                    shutil.copy(src_path, dst_path)
                    
                    # Create a text file with metadata
                    meta_path = os.path.join(category_dir, f"{img_id}_metadata.txt")
                    with open(meta_path, 'w') as f:
                        # Add metadata for this image
                        img_row = meta_df[meta_df['isic_id'] == img_id].iloc[0]
                        for meta_col in meta_df.columns:
                            try:
                                value = img_row[meta_col]
                                f.write(f"{meta_col}: {value}\n")
                            except:
                                pass
    
    print(f"Sample visualizations created in {VISUALIZATION_DIR}")

def find_images_with_metadata(meta_df, metadata_filters=None):
    """
    Find images that match specific metadata filters.
    
    Args:
        meta_df: Metadata dataframe
        metadata_filters: Dict of column:value pairs to filter metadata
        
    Returns:
        Filtered dataframe with images matching the criteria
    """
    if metadata_filters is None:
        print("No metadata filters specified")
        return None
    
    # Start with the full metadata dataframe
    filtered_df = meta_df.copy()
    
    # Apply filters
    for col, value in metadata_filters.items():
        if col in filtered_df.columns:
            filtered_df = filtered_df[filtered_df[col] == value]
        else:
            print(f"Column '{col}' not found in metadata")
    
    print(f"Found {len(filtered_df)} images matching the metadata criteria")
    
    # Display some statistics on the filtered set
    for col in filtered_df.columns:
        if filtered_df[col].dtype == 'object' and filtered_df[col].nunique() < 10:
            counts = filtered_df[col].value_counts()
            print(f"\n{col} distribution in filtered set:")
            for val, count in counts.items():
                print(f"{val}: {count} images ({count/len(filtered_df)*100:.2f}%)")
    
    return filtered_df

def create_balanced_dataset(meta_df, category_column, output_dir='data/balanced_dataset'):
    """
    Create a balanced dataset by selecting equal numbers of images for each category.
    
    Args:
        meta_df: Metadata dataframe
        category_column: Column to use for balancing (e.g., 'diagnosis', 'benign_malignant')
        output_dir: Directory to save the balanced dataset
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if we have the category column
    if category_column not in meta_df.columns:
        print(f"No '{category_column}' column found. Cannot create balanced dataset.")
        return None
    
    # Get all unique categories, excluding NaN
    categories = meta_df[category_column].dropna().unique()
    
    # Find the minimum class size
    min_class_size = float('inf')
    for category in categories:
        class_size = len(meta_df[meta_df[category_column] == category])
        min_class_size = min(min_class_size, class_size)
    
    # Use a reasonable number if the minimum is too small
    samples_per_class = min(200, min_class_size)
    print(f"Creating balanced dataset with {samples_per_class} samples per {category_column}")
    
    # Create a CSV to record the balanced dataset
    balanced_csv_path = os.path.join(output_dir, 'balanced_dataset.csv')
    
    # Initialize empty dataframe for balanced dataset
    balanced_df = pd.DataFrame()
    
    # For each category, select random samples
    for category in categories:
        print(f"Processing {category_column}: {category}")
        
        # Get all images for this category
        category_df = meta_df[meta_df[category_column] == category]
        
        # Select random samples
        if len(category_df) > samples_per_class:
            category_df = category_df.sample(n=samples_per_class, random_state=42)
        
        # Add to balanced dataset
        balanced_df = pd.concat([balanced_df, category_df])
    
    # Save the balanced dataset
    balanced_df.to_csv(balanced_csv_path, index=False)
    print(f"Balanced dataset saved to {balanced_csv_path}")
    
    return balanced_df

if __name__ == "__main__":
    # Analyze the metadata
    meta_df = analyze_metadata()
    
    if meta_df is not None:
        # Create sample visualizations
        create_sample_visualization(meta_df)
        
        # Example: Find images with specific metadata
        filters = {
            'sex': 'male',
            'anatom_site_general': 'head/neck'
        }
        filtered_df = find_images_with_metadata(meta_df, filters)
        
        # Example: Create a balanced dataset
        balanced_df = create_balanced_dataset(meta_df, 'diagnosis') 