#!/usr/bin/env python3
from __future__ import annotations

import json
import os

from wakeword.elevenlabs import ElevenLabsClient


def main() -> None:
    client = ElevenLabsClient.from_env(
        api_key_env=os.environ.get("ELEVENLABS_API_KEY_ENV", "ELEVENLABS_API_KEY")
    )
    data = client.list_voices()
    voices = data.get("voices", [])
    print("Available voices:")
    for v in voices:
        print(f"- {v.get('name')}  (id: {v.get('voice_id')})")

    print("\nRaw JSON:")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
