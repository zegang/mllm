import os
import urllib.request

def download_file(url, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    print(f"Downloading {url} to {filename}...")
    urllib.request.urlretrieve(url, filename)

if __name__ == "__main__":
    # Sample Image (A dog on a beach)
    image_url = "https://images.pexels.com/photos/1108099/pexels-photo-1108099.jpeg"
    # Sample Video (Short clip of a person walking)
    video_url = "https://v.pexels.com/video-files/4440959/4440959-uhd_2160_3840_30fps.mp4"

    base_path = "./"
    
    try:
        download_file(image_url, os.path.join(base_path, "sample_image.jpg"))
        download_file(video_url, os.path.join(base_path, "sample_video.mp4"))
        print("Successfully downloaded sample data.")
    except Exception as e:
        print(f"Failed to download: {e}")
        print("Please ensure you have an active internet connection.")