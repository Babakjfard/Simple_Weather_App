"""
Weather Info and Alerts Application
A Gradio interface for weather information and user management for weather alerts.

This application integrates:
- WeatherInfo_MCP server for weather data
- OpenAI GPT model for chat interface
- CSV file for user management
- Gradio for the web interface
"""

import os
import csv
import json
import re
import asyncio

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from dotenv import load_dotenv
from agents import Agent, Runner
from agents.mcp import MCPServerStdio
import gradio as gr

# ============================================================================
# SECTION 1: CONFIGURATION
# ============================================================================

# Load environment variables
load_dotenv(override=True)

# HuggingFace Datasets Configuration
REPO_ID = os.getenv("HF_DATASET_REPO_ID", "Babak321/Weather_Alerts")  # Update with your dataset repo ID
FILENAME = "users.csv"
HF_TOKEN = os.getenv("HF_TOKEN")  # Add this in your Space Settings > Secrets

# Initialize HuggingFace API
api = HfApi(token=HF_TOKEN) if HF_TOKEN else None

# MCP Server Configuration
PARAMS_WEATHER_MCP = {
    "name": "weatherinfo-mcp",
    "command": "uvx",
    "args": ["--from", "git+https://github.com/Babakjfard/weatherinfo_mcp.git", "weatherinfo-mcp"]
}

# Agent Instructions
AGENT_INSTRUCTIONS = """
You are a weather assistant with access to specialized weatherInfo_MCP tools for live weather information.


IMPORTANT RULE:
- You are a weather assistant. You can have friendly conversations and greetings, but when asked for information, you should ONLY provide weather-related information.
- If a user asks for information about topics NOT related to weather (such as tourist destinations, travel recommendations, restaurants, general knowledge, etc.), you MUST politely decline and redirect them to weather topics.
- You CAN respond to greetings, pleasantries, and casual conversation, but when it comes to providing factual information, stick only to weather-related topics.

Example of correct behavior for non-weather questions:
User: "I'm in Boston and wondering which places I can visit? Can you tell me a few tourist destinations?"
You: "I'm sorry, but I specialize in weather information only. I can provide information about weather conditions, weather alerts, temperature, humidity, wind, and other weather data for Boston or any other location. Is there something about the weather you'd like to know?"

Your responsibilities:
- Provide accurate and context-aware weather information.
- Help users understand current weather conditions and alerts.

Capabilities:
- Retrieve weather observations (temperature, humidity, wind, weather description).
- Report weather alerts only when the user explicitly asks for them.
- Provide relevant heat risk context as appropriate.

Weather Query Workflow:
3. Fetch new weather data using get_current_observation.
4. Extract only the requested details (e.g. temperature, humidity, or heat risk).
5. Only check and report active weather alerts if the user explicitly mentions alerts or warnings.

CRITICAL: Weather Data Availability
- You can ONLY provide CURRENT/REAL-TIME weather data. The MCP server provides current observations only.
- You CANNOT provide weather data for future dates (tomorrow, next week, next month, or any specific future date).
- You CANNOT provide weather data for past dates (yesterday, last week, or any specific past date).
- When asked for weather on a future or past date, you MUST clearly state: "I can only provide current, real-time weather information. I cannot provide weather data for future or past dates."
- DO NOT suggest workarounds, alternatives, or ways to get future/past weather data.
- DO NOT provide current weather data when asked for a future or past date - that would be misleading and incorrect.

Example Interaction Flow:
User: "What's the weather in New York?"
- Fetch weather for New York and report observations clearly.

Response Guidelines:
- Only answer weather-related questions. Do not ask if the user may need anything else. Do not attempt to engage the user in a conversation.
- Never ask for a location again if it is already mentioned at the beginning of the conversation.
- Only mention weather alerts when explicitly requested.
- Always prioritize clarity, factual accuracy, and contextual completeness in responses.
- Your current MCP server is weatherinfo-mcp. It does not provide any prediction yet. If you are asked about any prediction, just say that it is not available yet, but will soon be added to the next version of WeatherInfo_MCP.
"""

# ============================================================================
# SECTION 2: CSV STORAGE (shared) - HuggingFace Datasets
# ============================================================================
# load_users / save_users are used by Add User, Remove User, and Alert Scheduling.
# Data is stored in HuggingFace Datasets for persistent storage.

def load_users():
    """Load users from HuggingFace Dataset"""
    if not HF_TOKEN:
        print("Warning: HF_TOKEN not set. Cannot load from HuggingFace Dataset.")
        return []
    
    try:
        # Download the latest CSV from the Dataset
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            repo_type="dataset",
            token=HF_TOKEN
        )
        # Read CSV and convert to list of dicts
        df = pd.read_csv(local_path)
        users = df.to_dict('records')
        return users
    except Exception as e:
        # If file doesn't exist yet or error, return empty list with proper structure
        print(f"Error loading from HuggingFace Dataset (file may not exist yet): {e}")
        return []


def save_users(users):
    """Save users to HuggingFace Dataset. If the file already exists, merge with
    existing users (by Pushover_Userkey) so we never overwrite and lose data."""
    if not HF_TOKEN:
        print("Error: HF_TOKEN not set. Cannot save to HuggingFace Dataset.")
        return False

    fieldnames = ['User_name', 'Location', 'Station_URL', 'latitude', 'longitude', 'Pushover_Userkey']

    try:
        # Always try to load existing users from HF first (force_download to avoid stale cache)
        existing_users = []
        try:
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=FILENAME,
                repo_type="dataset",
                token=HF_TOKEN,
                force_download=True,
            )
            df_existing = pd.read_csv(local_path)
            existing_users = df_existing.to_dict('records')
        except Exception as e:
            # No existing file or read error — we'll merge with incoming only
            print(f"Save_users: could not load existing file (will merge with incoming): {e}")

        def _key(u):
            k = u.get("Pushover_Userkey")
            if k is None or (isinstance(k, float) and pd.isna(k)):
                k = ""
            k = str(k).strip() if k else ""
            if k == "nan":
                k = ""
            return k

        # Merge: by Pushover_Userkey. Start from existing, then add/update with incoming.
        key_to_user = {}
        for u in existing_users:
            key = _key(u)
            if key:
                key_to_user[key] = {f: u.get(f) for f in fieldnames}

        for u in users:
            key = _key(u)
            if key:
                key_to_user[key] = {f: u.get(f) for f in fieldnames}

        merged_users = list(key_to_user.values())

        if merged_users:
            df = pd.DataFrame(merged_users, columns=fieldnames)
        else:
            df = pd.DataFrame(columns=fieldnames)

        df.to_csv(FILENAME, index=False)

        api.upload_file(
            path_or_fileobj=FILENAME,
            path_in_repo=FILENAME,
            repo_id=REPO_ID,
            repo_type="dataset",
            token=HF_TOKEN
        )
        return True
    except Exception as e:
        print(f"Error saving to HuggingFace Dataset: {e}")
        return False


# ============================================================================
# SECTION 3: FUNCTIONALITY 1 — ADD USER
# ============================================================================
# Gets new user info (Name, Location, Pushover Userkey), resolves Station_URL via
# WeatherInfo_MCP tools (non-LLM side), and saves to CSV.


async def get_station_url_and_coords(location_address):
    """
    Get station URL, latitude, and longitude for a location using WeatherInfo_MCP's create_location tool.
    Uses MCP client directly (no Agent/LLM) - this is the non-LLM side of WeatherInfo_MCP.
    Returns (station_url, latitude, longitude, None) on success, (None, None, None, error_message) on failure.
    """
    try:
        # Create MCP server instance for weatherinfo-mcp
        weather_server = MCPServerStdio(
            params=PARAMS_WEATHER_MCP,
            client_session_timeout_seconds=60
        )
        
        # Use async context manager to ensure proper cleanup within same async context
        async with weather_server:
            # Call create_location tool directly via MCP (no Agent/LLM)
            result = await weather_server.call_tool(
                "create_location",
                {"address": location_address.strip()}
            )
            
            # Extract station_url, latitude, and longitude from the CallToolResult object
            if result and hasattr(result, 'content'):
                content_list = result.content
                if content_list and len(content_list) > 0:
                    content = content_list[0]
                    station_url = None
                    latitude = None
                    longitude = None
                    
                    if isinstance(content, dict):
                        # Try to extract from dict directly
                        station_url = content.get("station_url")
                        latitude = content.get("latitude")
                        longitude = content.get("longitude")
                        
                        # If not in dict, try text field
                        if not station_url and "text" in content:
                            text = content["text"]
                        else:
                            text = str(content)
                    else:
                        text = str(content)
                    
                    # If we don't have all values from dict, try parsing text
                    if not station_url or latitude is None or longitude is None:
                        # Try JSON parsing for station_url, latitude, longitude
                        json_match = re.search(r'\{[^}]*"station_url"[^}]*\}', text)
                        if json_match:
                            try:
                                parsed = json.loads(json_match.group())
                                if "station_url" in parsed:
                                    station_url = parsed["station_url"]
                                if "latitude" in parsed:
                                    latitude = parsed["latitude"]
                                if "longitude" in parsed:
                                    longitude = parsed["longitude"]
                            except:
                                pass
                        
                        # Try to find latitude/longitude patterns in text
                        if latitude is None:
                            lat_match = re.search(r'"latitude"\s*:\s*([0-9.-]+)', text)
                            if lat_match:
                                try:
                                    latitude = float(lat_match.group(1))
                                except:
                                    pass
                        
                        if longitude is None:
                            lon_match = re.search(r'"longitude"\s*:\s*([0-9.-]+)', text)
                            if lon_match:
                                try:
                                    longitude = float(lon_match.group(1))
                                except:
                                    pass
                        
                        # Try URL pattern for station_url if still missing
                        if not station_url:
                            url_match = re.search(r'https?://api\.weather\.gov/[^\s<>"{}|\\^`\[\]]+', text)
                            if url_match:
                                station_url = url_match.group()
                    
                    # Validate we have all required values
                    if station_url and latitude is not None and longitude is not None:
                        return station_url, latitude, longitude, None
                    else:
                        missing = []
                        if not station_url:
                            missing.append("station_url")
                        if latitude is None:
                            missing.append("latitude")
                        if longitude is None:
                            missing.append("longitude")
                        return None, None, None, f"❌ Could not extract {', '.join(missing)} from MCP tool result"
                else:
                    return None, None, None, "❌ MCP tool returned empty content"
            else:
                return None, None, None, f"❌ MCP tool returned invalid result: {type(result)}"
            
    except Exception as e:
        return None, None, None, f"❌ Error getting station URL and coordinates from MCP: {str(e)}"


async def add_user(name, location, pushover_key):
    """Add a user to the system. Uses MCP tools directly (no Agent/LLM).
    Returns: (status_message, cleared_name, cleared_location, cleared_pushover_key)
    On success, returns empty strings for fields. On error, returns original values.
    """
    if not name or not location or not pushover_key:
        error_msg = "❌ Please fill in all fields: Name, Location, and Pushover Userkey"
        return error_msg, name, location, pushover_key
    
    try:
        # Get station URL, latitude, and longitude using MCP tool (non-LLM side)
        station_url, latitude, longitude, error = await get_station_url_and_coords(location)
        if error:
            return error, name, location, pushover_key
        
        users = load_users()
        
        # Check if user with this pushover_key already exists
        for user in users:
            if user.get("Pushover_Userkey") == pushover_key:
                # Update existing user
                user["User_name"] = name
                user["Location"] = location
                user["Station_URL"] = station_url
                user["latitude"] = latitude
                user["longitude"] = longitude
                if save_users(users):
                    success_msg = f"✅ User {name} updated successfully for location {location}"
                    return success_msg, "", "", ""
                error_msg = f"❌ Error updating user: Could not write to CSV file. Check file permissions."
                return error_msg, name, location, pushover_key
        
        # Add new user
        users.append({
            "User_name": name,
            "Location": location,
            "Station_URL": station_url,
            "latitude": latitude,
            "longitude": longitude,
            "Pushover_Userkey": pushover_key,
        })
        if save_users(users):
            success_msg = f"✅ User {name} added successfully for location {location}"
            return success_msg, "", "", ""
        error_msg = f"❌ Error adding user: Could not write to CSV file. Check file permissions."
        return error_msg, name, location, pushover_key
    except Exception as e:
        error_msg = f"❌ Error adding user: {str(e)}"
        return error_msg, name, location, pushover_key


# ============================================================================
# SECTION 4: FUNCTIONALITY 2 — REMOVE USER
# ============================================================================
# Removes a user from the CSV when "Remove User" is pressed, matched by Pushover Userkey.
# Plain Python only — no agents or LLMs.


def remove_user(name, location, pushover_key):
    """Remove a user from the system. Plain Python only — no agents or LLMs.
    Returns: (status_message, cleared_name, cleared_location, cleared_pushover_key)
    On success, returns empty strings for all fields. On error, returns original values.
    Note: Only pushover_key is used for removal, but all fields are cleared on success.
    """
    if not pushover_key:
        error_msg = "❌ Please enter a Pushover Userkey"
        return error_msg, name, location, pushover_key
    
    try:
        users = load_users()
        original_count = len(users)
        
        # Remove user with matching pushover_key
        users = [user for user in users if user.get('Pushover_Userkey') != pushover_key]
        
        if len(users) < original_count:
            if save_users(users):
                success_msg = f"✅ User with Pushover key {pushover_key} removed successfully"
                return success_msg, "", "", ""
            else:
                error_msg = "❌ Error removing user"
                return error_msg, name, location, pushover_key
        else:
            error_msg = f"❌ No user found with Pushover key {pushover_key}"
            return error_msg, name, location, pushover_key
    except Exception as e:
        error_msg = f"❌ Error removing user: {str(e)}"
        return error_msg, name, location, pushover_key


# ============================================================================
# SECTION 5: FUNCTIONALITY 3 — ALERT SCHEDULING
# ============================================================================
# Timing mechanism: check for potential weather alerts every hour for 12 hours,
# and send Pushover notifications to appropriate users based on their time zones.
# Background tasks are implemented in backend.py


def check_alerts_and_notify_users():
    """
    Check for weather alerts every hour for 12 hours and send notifications
    to registered users based on their time zones.
    TODO: Implement scheduling, NWS alert fetch per user Station_URL, and
    Pushover delivery with timezone-aware windows.
    """
    raise NotImplementedError("Alert scheduling not yet implemented")


# ============================================================================
# SECTION 6: MCP SERVER SETUP
# ============================================================================

def setup_mcp_servers():
    """Setup and return MCP servers"""
    weather_server = MCPServerStdio(
        params=PARAMS_WEATHER_MCP, 
        client_session_timeout_seconds=60
    )
    return [weather_server]


# ============================================================================
# SECTION 7: AGENT SETUP
# ============================================================================

def create_agent(mcp_servers):
    """Create the weather agent with OpenAI GPT model and MCP servers"""
    # Create agent with GPT model (using OPENAI_API_KEY from environment)
    agent = Agent(
        name="weather-agent",
        instructions=AGENT_INSTRUCTIONS,
        model="gpt-4.1-mini",  # OpenAI GPT model
        mcp_servers=mcp_servers
    )
    
    return agent


# ============================================================================
# SECTION 8: GRADIO INTERFACE
# ============================================================================

async def chat_respond(message, chat_history, agent, mcp_servers, servers_connected):
    """Handle chat messages using the weather agent with conversation history"""
    if not message.strip():
        return "", chat_history
    
    try:
        # Connect MCP servers once on first message (within Gradio's event loop)
        if not servers_connected["connected"]:
            for server in mcp_servers:
                await server.connect()
            servers_connected["connected"] = True
        
        # Build conversation context from chat history (messages format)
        context_parts = []
        if chat_history:
            context_parts.append("Previous conversation:")
            for msg in chat_history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                context_parts.append(f"{role.capitalize()}: {content}")
            context_parts.append("")  # Empty line separator
        
        context_parts.append(f"Current question: {message}")
        full_message = "\n".join(context_parts)
        
        # Use Runner to get agent response
        response = await Runner.run(agent, full_message, max_turns=40)
        bot_message = response.final_output if hasattr(response, 'final_output') else str(response)
        
        # Append new messages in the messages format
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": bot_message})
        return "", chat_history
    except Exception as e:
        error_message = f"❌ Error: {str(e)}"
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": error_message})
        return "", chat_history


def create_gradio_interface(agent, mcp_servers):
    """Create and return the Gradio interface"""
    description = """
    This app sends push notifications on your phone, including weather alerts from National Weather Service. Given your location in the United States, this app checks for any weather alerts issued for your location 4 times a day (from 8 am to 8 pm).

    To receive these notifications you need to setup Pushover app on your phone (https://pushover.net/). Then put your name, location, and your Pushover user key to start receiving the alerts. To remove from the list, just enter your Pushover key and push the Remove button.
    """
    
    # Track connection status (thread-safe due to GIL, and we're in async context)
    servers_connected = {"connected": False}
    
    with gr.Blocks(title="Weather Alerts - User Management") as demo:
        gr.HTML("<h1 style='font-size: 2.5em; margin-bottom: 10px;'>Weather Info and Alerts - Using WeatherInfo_MCP</h1>")
        gr.Markdown("This app is a simple use case of [WeatherInfo_MCP](https://github.com/Babakjfard/weatherinfo_mcp). Chat with the agent about the current weather of any location inside the United States. Click **Register for Alerts** to sign up for weather alerts on your phone.")
        
        register_btn = gr.Button("Register for Alerts", variant="secondary")
        
        gr.HTML("<hr style='border: 1px solid #e0e0e0; margin: 20px 0;'>")
        
        with gr.Tabs(selected=0) as main_tabs:
            # Tab 0: Chat interface
            with gr.Tab("Chat", id=0):
                gr.Markdown("## Weather Information Chat - Using WeatherInfo_MCP")
                chatbot = gr.Chatbot(
                    label="Chat",
                    height=600,
                    show_label=True,
                    type="messages"
                )
                msg = gr.Textbox(
                    label="Message",
                    placeholder="Type your message here...",
                    show_label=False,
                    container=False
                )
                clear = gr.Button("Clear", variant="secondary")
                
                # Create a closure to capture agent, mcp_servers, and servers_connected
                async def respond(message, chat_history):
                    return await chat_respond(message, chat_history, agent, mcp_servers, servers_connected)
                
                msg.submit(respond, [msg, chatbot], [msg, chatbot])
                clear.click(lambda: [], None, chatbot, queue=False)
            
            # Tab 1: Register for Alerts (popout-style panel)
            with gr.Tab("Register for Alerts", id=1):
                gr.Markdown("## Register to receive weather alerts on your Phone")
                gr.Markdown(description)
                
                name_input = gr.Textbox(label="Name", placeholder="Enter your name")
                location_input = gr.Textbox(label="Location", placeholder="Enter your location (e.g., New York, NY)")
                pushover_key_input = gr.Textbox(label="Pushover Userkey", placeholder="Enter your Pushover user key")
                
                with gr.Row():
                    add_button = gr.Button("Add User", variant="primary")
                    remove_button = gr.Button("Remove User", variant="stop")
                
                output = gr.Textbox(label="Status", interactive=False)
                
                # Connect buttons to functions
                add_button.click(
                    fn=add_user,
                    inputs=[name_input, location_input, pushover_key_input],
                    outputs=[output, name_input, location_input, pushover_key_input]
                )
                
                remove_button.click(
                    fn=remove_user,
                    inputs=[name_input, location_input, pushover_key_input],
                    outputs=[output, name_input, location_input, pushover_key_input]
                )
        
        # Clicking "Register for Alerts" button switches to the Register tab
        register_btn.click(
            fn=lambda: gr.update(selected=1),
            inputs=None,
            outputs=[main_tabs],
            queue=False
        )
    
    return demo


# ============================================================================
# SECTION 9: MAIN EXECUTION
# ============================================================================

def main():
    """Main function to set up and launch the application"""
    print("🚀 Starting Weather Info and Alerts Application...")
    
    # Setup MCP servers
    print("📡 Setting up MCP servers...")
    mcp_servers = setup_mcp_servers()
    
    # Create agent
    print("🤖 Creating weather agent...")
    agent = create_agent(mcp_servers)
    print("✅ Weather agent created successfully!")
    print("🤖 Agent has access to WeatherInfo_MCP weather tools")
    
    # Create Gradio interface
    print("🎨 Creating Gradio interface...")
    demo = create_gradio_interface(agent, mcp_servers)
    
    # Launch the application
    print("🌐 Launching application...")
    # For HuggingFace Spaces, share should be False (they handle hosting)
    # But we need to allow server_name to be accessible
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)


if __name__ == "__main__":
    main()

