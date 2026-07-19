"""
AudioFeedback.py
----------------
Converts detected object / recognition results into spoken audio feedback
for the visually impaired user, using Google Text-to-Speech (gTTS) and
playsound, run on a background thread so detection isn't blocked while
audio plays.
"""

import os
from threading import Thread

from gtts import gTTS
from playsound import playsound

PLAY_DIR = "play"


def ensure_play_dir():
    os.makedirs(PLAY_DIR, exist_ok=True)


def delete_play_directory():
    """Removes any leftover .mp3 files from the play/ directory."""
    ensure_play_dir()
    for f in os.listdir(PLAY_DIR):
        if f.endswith(".mp3"):
            try:
                os.remove(os.path.join(PLAY_DIR, f))
            except OSError:
                pass


class _PlayThread(Thread):
    def __init__(self, text, play_id):
        super().__init__()
        self.text = text
        self.play_id = play_id

    def run(self):
        ensure_play_dir()
        mp3_path = os.path.join(PLAY_DIR, f"{self.play_id}.mp3")
        try:
            tts = gTTS(text=self.text, lang="en", slow=False)
            tts.save(mp3_path)
            playsound(mp3_path)
        except Exception as exc:  # network issues, audio device issues, etc.
            print(f"[AudioFeedback] Could not play audio: {exc}")
        finally:
            # Clean up the file once played
            if os.path.exists(mp3_path):
                try:
                    os.remove(mp3_path)
                except OSError:
                    pass


def speak(text, play_id):
    """
    Speaks `text` aloud on a background thread, so the main detection
    loop keeps running. `play_id` should be a unique/incrementing counter
    per call so mp3 filenames don't collide.
    """
    thread = _PlayThread(text, play_id)
    thread.start()
    return thread
