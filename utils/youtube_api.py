# youtube_sentiment_dashboard/utils/youtube_api.py

import os
import time
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', 'api_key.env'))
API_KEY = os.getenv("YOUTUBE_API_KEY")


def get_youtube_service():
    """
    Initializes and returns a YouTube API service object.
    Returns None if the API key is missing or invalid.
    """
    if not API_KEY or API_KEY == "YOUR_API_KEY_HERE":
        print("ERROR: YouTube API key is missing or not set. Please set it in api_key.env")
        return None
    try:
        return build('youtube', 'v3', developerKey=API_KEY)
    except Exception as e:
        print(f"Error building YouTube service: {e}")
        return None


def get_live_chat_id(video_id):
    """
    Fetches the live chat ID for a given YouTube video ID.
    """
    youtube = get_youtube_service()
    if not youtube:
        return None, "API service could not be initialized."

    try:
        response = youtube.videos().list(
            part="liveStreamingDetails",
            id=video_id
        ).execute()

        if not response.get("items"):
            return None, "Video not found or no live stream details available."

        live_streaming_details = response["items"][0].get("liveStreamingDetails")
        if live_streaming_details and "activeLiveChatId" in live_streaming_details:
            return live_streaming_details["activeLiveChatId"], None
        else:
            return None, "This video does not have a live chat or the stream has ended."

    except HttpError as e:
        if e.resp.status == 403:
            return None, "Failed to get live chat ID: Check your YouTube API key and quotas."
        return None, f"An HTTP error occurred: {e}"
    except Exception as e:
        return None, f"An unexpected error occurred: {e}"


def get_live_chat_messages(live_chat_id, page_token=None):
    """
    Fetches live chat messages for a given live chat ID.
    Handles pagination using page_token.
    """
    youtube = get_youtube_service()
    if not youtube:
        return [], None, "API service could not be initialized."

    try:
        response = youtube.liveChatMessages().list(
            liveChatId=live_chat_id,
            part="id,snippet,authorDetails",
            pageToken=page_token
        ).execute()

        messages = response.get("items", [])
        next_page_token = response.get("nextPageToken")
        polling_interval = response.get("pollingIntervalMillis", 5000) / 1000  # Convert to seconds

        return messages, next_page_token, polling_interval, None

    except HttpError as e:
        error_message = f"An HTTP error occurred: {e}"
        # Handle rate limit exceeded
        if 'rateLimitExceeded' in str(e):
            error_message = "YouTube API rate limit exceeded. Please wait and try again later."
        elif e.resp.status == 403 and 'liveChatEnded' in str(e):
            error_message = "The live chat has ended."
        return [], page_token, 5, error_message # Return empty list and old page token
    except Exception as e:
        return [], page_token, 5, f"An unexpected error occurred: {e}"


def get_video_comments(video_id):
    """
    Fetches all comments for a given YouTube video ID.
    """
    youtube = get_youtube_service()
    if not youtube:
        return [], "API service could not be initialized."

    comments = []
    next_page_token = None

    while True:
        try:
            request = youtube.commentThreads().list(
                part='snippet',
                videoId=video_id,
                maxResults=100,
                pageToken=next_page_token,
                textFormat='plainText'
            )
            response = request.execute()

            for item in response['items']:
                comment = item['snippet']['topLevelComment']['snippet']
                comments.append({
                    "snippet": {
                        "publishedAt": comment['publishedAt'],
                        "displayMessage": comment['textDisplay']
                    },
                    "authorDetails": {
                        "displayName": comment['authorDisplayName']
                    }
                })

            next_page_token = response.get('nextPageToken')

            if not next_page_token:
                break

        except HttpError as e:
            if e.resp.status == 403 and 'commentsDisabled' in str(e):
                return [], "Comments are disabled for this video."
            return [], f"An HTTP error occurred: {e}"
        except Exception as e:
            return [], f"An unexpected error occurred: {e}"

    return comments, None
