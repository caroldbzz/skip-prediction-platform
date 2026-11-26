"""Cliente autenticado da Web API do Spotify, compartilhado pelos scripts de ingestão."""
from dotenv import load_dotenv
import spotipy
from spotipy.oauth2 import SpotifyOAuth

SCOPES = "user-read-recently-played user-top-read user-library-read"


def get_client() -> spotipy.Spotify:
    load_dotenv()  # lê SPOTIPY_CLIENT_ID, SPOTIPY_CLIENT_SECRET, SPOTIPY_REDIRECT_URI
    auth = SpotifyOAuth(scope=SCOPES, cache_path=".spotify_cache", open_browser=True)
    return spotipy.Spotify(auth_manager=auth)
