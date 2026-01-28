"""
Backend functions for weather alert scheduling and background tasks.

This module handles timezone detection, alert checking, and notification scheduling
that run independently from the Gradio UI.
"""

import os
from datetime import datetime

import pandas as pd
import pytz
import requests
from apscheduler.schedulers.blocking import BlockingScheduler
from geopy.geocoders import Nominatim
from huggingface_hub import hf_hub_download
from pushover import Client, init
from timezonefinder import TimezoneFinder
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# HuggingFace Datasets Configuration (shared with app.py)
REPO_ID = os.getenv("HF_DATASET_REPO_ID", "Babak321/Weather_Alerts")
FILENAME = "users.csv"
HF_TOKEN = os.getenv("HF_TOKEN")

# Pushover Configuration
PUSHOVER_APP_TOKEN = os.getenv("PUSHOVER_TOKEN")  # Application API Token
if PUSHOVER_APP_TOKEN:
    init(PUSHOVER_APP_TOKEN)

# Initialize timezone tools (shared across functions)
_geolocator = Nominatim(user_agent="WeatherInfoAndAlerts/1.0")
_tf = TimezoneFinder()


def get_local_time(location_address):
    """
    Get the current local time for a given location (city name or address).
    
    Args:
        location_address: City name or address string (e.g., "New York, NY" or "Boston, MA")
    
    Returns:
        str: Local time in format 'YYYY-MM-DD HH:MM:SS' or error message if failed
    """
    try:
        # Get coordinates from location address
        location = _geolocator.geocode(location_address)
        if not location:
            return "Error: Location not found"
        
        # Get timezone string (e.g., "America/New_York")
        tz_str = _tf.timezone_at(lng=location.longitude, lat=location.latitude)
        if not tz_str:
            return "Error: Timezone not found"
        
        # Get current time in that timezone
        target_tz = pytz.timezone(tz_str)
        local_time = datetime.now(target_tz)
        return local_time.strftime('%Y-%m-%d %H:%M:%S')
    except Exception as e:
        return f"Error: {str(e)}"


def add_local_time_to_users():
    """
    Load users from HuggingFace Dataset and add a 'local_time' column
    with the current local time for each user's location.
    
    Returns:
        pd.DataFrame: DataFrame with columns: User_name, Location, Station_URL, 
                     Pushover_Userkey, local_time
    """
    if not HF_TOKEN:
        print("Warning: HF_TOKEN not set. Cannot load from HuggingFace Dataset.")
        return pd.DataFrame(columns=["User_name", "Location", "Station_URL", "latitude", "longitude", "Pushover_Userkey", "local_time"])
    
    try:
        # Download the latest CSV from the Dataset
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            repo_type="dataset",
            token=HF_TOKEN
        )
        # Read CSV into DataFrame
        df = pd.read_csv(local_path)
        
        # Add local_time column by applying get_local_time to each Location
        df["local_time"] = df["Location"].apply(get_local_time)
        
        return df
    except Exception as e:
        # If file doesn't exist yet or error, return empty DataFrame with proper structure
        print(f"Error loading from HuggingFace Dataset (file may not exist yet): {e}")
        return pd.DataFrame(columns=["User_name", "Location", "Station_URL", "Pushover_Userkey", "local_time"])


def limit_alert_checkings(df):
    """
    Filter DataFrame to only include rows where local_time is within 20 minutes
    of the alert check times: 8:00 AM, 12:00 PM, 4:00 PM, 8:00 PM.
    
    Args:
        df: pandas DataFrame with 'local_time' column (format: 'YYYY-MM-DD HH:MM:SS')
    
    Returns:
        pd.DataFrame: Filtered DataFrame with only users whose local_time is within
                     the alert check windows (±20 minutes tolerance)
    """
    if df.empty or 'local_time' not in df.columns:
        return df
    
    # Define alert check times (target hours)
    alert_times = [8, 12, 16, 20]  # 8 AM, 12 PM, 4 PM, 8 PM
    tolerance_minutes = 20
    
    def is_within_alert_window(local_time_str):
        """Check if local_time is within ±20 minutes of any alert check time"""
        try:
            # Parse the local_time string
            if local_time_str.startswith("Error"):
                return False
            
            dt = datetime.strptime(local_time_str, '%Y-%m-%d %H:%M:%S')
            current_hour = dt.hour
            current_minute = dt.minute
            current_time_minutes = current_hour * 60 + current_minute
            
            # Check each alert time window
            for target_hour in alert_times:
                target_time_minutes = target_hour * 60
                lower_bound = target_time_minutes - tolerance_minutes
                upper_bound = target_time_minutes + tolerance_minutes
                
                # Handle wrap-around for early morning (7:40-8:20)
                if target_hour == 8 and current_hour == 23:
                    # Skip - this would be previous day
                    continue
                
                if lower_bound <= current_time_minutes <= upper_bound:
                    return True
            
            return False
        except Exception as e:
            print(f"Error parsing local_time '{local_time_str}': {e}")
            return False
    
    # Filter DataFrame
    mask = df['local_time'].apply(is_within_alert_window)
    return df[mask].copy()


def get_alerts(latitude, longitude):
    """
    Get active weather alerts for a location using NWS API.
    
    Args:
        latitude: Latitude coordinate (float)
        longitude: Longitude coordinate (float)
    
    Returns:
        str: Formatted alert message if alerts exist, None if no alerts
    """
    try:
        # Construct points URL
        points_url = f"https://api.weather.gov/points/{latitude},{longitude}"
        
        # Fetch location info
        response = requests.get(points_url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Get forecast zone URL
        forecast_zone_url = data['properties']['forecastZone']
        zone_id = forecast_zone_url.split('/')[-1]
        
        # Get alerts for the zone
        alerts_url = f"https://api.weather.gov/alerts/active?zone={zone_id}"
        alerts_response = requests.get(alerts_url, timeout=10)
        alerts_response.raise_for_status()
        alerts_data = alerts_response.json()
        
        alerts = alerts_data.get('features', [])
        
        if alerts:
            # Format alert message
            alert_lines = ["Current Weather Alerts and Notifications"]
            alert_lines.append("=" * 40)
            
            for alert in alerts:
                properties = alert.get('properties', {})
                alert_lines.append(f"Title: {properties.get('headline', 'N/A')}")
                alert_lines.append(f"Event: {properties.get('event', 'N/A')}")
                alert_lines.append(f"Description: {properties.get('description', 'N/A')}")
                alert_lines.append(f"Instructions: {properties.get('instruction', 'N/A')}")
                alert_lines.append("-" * 40)
            
            return "\n".join(alert_lines)
        else:
            #return None
            return "Good newsNo alerts found"
            
    except requests.RequestException as e:
        print(f"Error fetching alerts from NWS API: {e}")
        return None
    except KeyError as e:
        print(f"Error parsing NWS API response: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error getting alerts: {e}")
        return None


def who_receives_alert(df):
    """
    Filter DataFrame to only include users who have active weather alerts,
    and add alert messages to a new column.
    
    Args:
        df: pandas DataFrame with 'latitude' and 'longitude' columns
    
    Returns:
        pd.DataFrame: Filtered DataFrame with only users who have alerts,
                     including a new 'alert_message' column with formatted alert text
    """
    if df.empty or 'latitude' not in df.columns or 'longitude' not in df.columns:
        return df
    
    # Apply get_alerts to each row and create alert_message column
    df['alert_message'] = df.apply(
        lambda row: get_alerts(row['latitude'], row['longitude']),
        axis=1
    )
    
    # Filter to only keep rows where alert_message is not None
    df_filtered = df[df['alert_message'].notna()].copy()
    
    return df_filtered


def push_alerts(df):
    """
    Send push notifications to users who have active weather alerts.
    
    Args:
        df: pandas DataFrame with 'User_name', 'alert_message', and 'Pushover_Userkey' columns
    
    Returns:
        int: Number of notifications successfully sent
    """
    # Early return if DataFrame is empty
    if df.empty:
        print("No users with alerts to notify.")
        return 0
    
    # Check for required columns
    if 'alert_message' not in df.columns or 'Pushover_Userkey' not in df.columns:
        print("Warning: DataFrame missing required columns for push notifications")
        return 0
    
    # Check if Pushover is configured
    if not PUSHOVER_APP_TOKEN:
        print("Error: PUSHOVER_TOKEN not set. Cannot send push notifications.")
        return 0
    
    sent_count = 0
    
    for _, row in df.iterrows():
        try:
            user_name = row.get('User_name', 'User')
            alert_message = row.get('alert_message')
            user_key = row.get('Pushover_Userkey')
            
            if not user_key or not alert_message:
                print(f"Skipping row: missing user_key or alert_message")
                continue
            
            # Prepend greeting to alert message
            full_message = f"Hello, {user_name}\n\n{alert_message}"
            
            # Create a client for this specific user
            client = Client(user_key)
            
            # Send the message
            client.send_message(full_message)
            print(f"Sent alert notification to {user_name} ({user_key})")
            sent_count += 1
            
        except Exception as e:
            print(f"Error sending notification to user {row.get('User_name', 'Unknown')}: {e}")
            continue
    
    return sent_count


def run_alert_check_workflow():
    """
    Complete workflow to check and send weather alerts to users.
    This function runs the entire alert checking and notification process.
    """
    print(f"\n{'='*60}")
    print(f"Starting alert check workflow at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
    
    try:
        # Step 1: Load users and add local_time column
        print("\n[Step 1] Loading users and calculating local times...")
        users_with_times = add_local_time_to_users()
        
        if users_with_times.empty:
            print("No users found in dataset. Exiting workflow.")
            return
        
        print(f"Loaded {len(users_with_times)} users")
        
        # Step 2: Filter to users whose local time is within alert check windows
        print("\n[Step 2] Filtering users within alert check time windows...")
        alert_check_times = limit_alert_checkings(users_with_times)
        
        if alert_check_times.empty:
            print("No users are currently within alert check time windows. Exiting workflow.")
            return
        
        print(f"Found {len(alert_check_times)} users in alert check windows")
        
        # Step 3: Check alerts for each user and filter to those with active alerts
        print("\n[Step 3] Checking for active weather alerts...")
        final_alert_receivers = who_receives_alert(alert_check_times)
        
        if final_alert_receivers.empty:
            print("No active weather alerts found for any users. Exiting workflow.")
            return
        
        print(f"Found {len(final_alert_receivers)} users with active alerts")
        
        # Step 4: Send push notifications
        print("\n[Step 4] Sending push notifications...")
        sent_count = push_alerts(final_alert_receivers)
        
        print(f"\n{'='*60}")
        print(f"Workflow completed. Sent {sent_count} notification(s).")
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"\n❌ Error in alert check workflow: {e}")
        import traceback
        traceback.print_exc()


def start_scheduler():
    """
    Start the APScheduler to run alert checks every hour at HH:00.
    This function blocks and runs indefinitely.
    """
    scheduler = BlockingScheduler()
    
    # Schedule the workflow to run every hour at minute 0 (HH:00)
    scheduler.add_job(
        run_alert_check_workflow,
        trigger='cron',
        minute=0,  # Run at minute 0 of every hour
        id='hourly_alert_check',
        name='Hourly Weather Alert Check'
    )
    
    print("="*60)
    print("Weather Alert Scheduler Started")
    print("="*60)
    print("Alert checks will run every hour at HH:00")
    print("Press Ctrl+C to stop the scheduler")
    print("="*60)
    
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("\nScheduler stopped.")


if __name__ == "__main__":
    # Run workflow immediately on startup, then start scheduler
    print("Running initial alert check...")
    run_alert_check_workflow()
    
    # Start scheduler for hourly runs
    start_scheduler()

