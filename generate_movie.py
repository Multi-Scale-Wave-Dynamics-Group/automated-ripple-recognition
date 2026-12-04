#!/usr/bin/env python3
"""
Script to generate a movie from PNG images in classified_plots_RippleCNN folder
"""

import cv2
import os
import glob
import numpy as np
from pathlib import Path

def create_movie_from_images(image_folder, output_video, fps=5, sort_by_name=True):
    """
    Create a movie from a folder of images
    
    Parameters:
    -----------
    image_folder : str
        Path to folder containing PNG images
    output_video : str
        Path for output video file
    fps : int
        Frames per second for the output video
    sort_by_name : bool
        Whether to sort images by filename
    """
    
    # Get all PNG files in the folder
    image_pattern = os.path.join(image_folder, "*.png")
    images = glob.glob(image_pattern)
    
    if not images:
        print(f"No PNG images found in {image_folder}")
        return
    
    # Sort images by filename (which contains timestamps)
    if sort_by_name:
        images.sort()
    
    print(f"Found {len(images)} images")
    print(f"First image: {os.path.basename(images[0])}")
    print(f"Last image: {os.path.basename(images[-1])}")
    
    # Read the first image to get dimensions
    first_image = cv2.imread(images[0])
    if first_image is None:
        print(f"Error reading first image: {images[0]}")
        return
    
    height, width, layers = first_image.shape
    print(f"Image dimensions: {width}x{height}")
    
    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or 'XVID', 'MJPG', 'X264'
    video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # Write each image to the video
    for i, image_path in enumerate(images):
        img = cv2.imread(image_path)
        if img is None:
            print(f"Warning: Could not read image {image_path}, skipping...")
            continue
        
        video_writer.write(img)
        
        # Print progress every 10 images
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(images)} images...")
    
    # Release the video writer
    video_writer.release()
    print(f"\nMovie created successfully: {output_video}")
    print(f"Total frames: {len(images)}")
    print(f"Duration: {len(images)/fps:.2f} seconds")
    print(f"FPS: {fps}")

def main():
    # Configuration
    image_folder = "/glade/campaign/univ/uerf0005/scratch/RRP/classified_plots_RippleSE"
    output_video = "/glade/campaign/univ/uerf0005/scratch/RRP/classified_ripples_movie.mov"
    fps = 5  # Frames per second - adjust as needed
    
    print("="*60)
    print("Generating Movie from Classified Ripple Plots")
    print("="*60)
    print(f"Input folder: {image_folder}")
    print(f"Output video: {output_video}")
    print(f"FPS: {fps}")
    print("="*60)
    
    # Create the movie
    create_movie_from_images(image_folder, output_video, fps=fps)
    
    print("\nDone!")

if __name__ == "__main__":
    main()
