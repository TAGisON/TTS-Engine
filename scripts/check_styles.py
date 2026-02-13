import edge_tts, asyncio, json
async def check():
    voices = await edge_tts.list_voices()
    # Print all keys of first voice to understand data structure
    if voices:
        print("Keys:", list(voices[0].keys()))
        print("Sample:", json.dumps(voices[0], indent=2))
    # Look for any voice with extra capabilities
    for v in voices:
        extra_keys = [k for k in v.keys() if k not in ('Name','ShortName','Gender','Locale','SuggestedCodec','FriendlyName','Status','VoiceTag')]
        if extra_keys:
            print(f"EXTRA: {v['ShortName']} has {extra_keys}")
    # Check English voices with emotion capability
    en_voices = [v for v in voices if 'en-US' in v.get('ShortName','') or 'en-IN' in v.get('ShortName','')]
    print(f"\nEN voices: {len(en_voices)}")
    for v in en_voices:
        print(f"  {v['ShortName']} ({v['Gender']})")
asyncio.run(check())
