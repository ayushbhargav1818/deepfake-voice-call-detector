import os
import asyncio
import edge_tts

# Target directory
OUTPUT_DIR = os.path.join("data", "raw", "fake")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Variety of AI voices (Indian, US, UK, Male, Female)
VOICES = [
    "en-IN-PrabhatNeural",  # Indian English Male
    "en-IN-NeerjaNeural",   # Indian English Female
    "en-US-GuyNeural",      # US English Male
    "en-US-JennyNeural",    # US English Female
    "en-GB-RyanNeural",     # UK English Male
    "en-GB-SoniaNeural",    # UK English Female
]

# Realistic phrases (banking scam, urgent calls, normal chats)
PHRASES = [
    "Hello, this is an urgent call from your bank regarding suspicious activity on your credit card.",
    "Please share the one-time password sent to your mobile number to avoid account suspension.",
    "Hey Ayush, are we still meeting for the project discussion this evening?",
    "Congratulations! You have been pre-approved for a personal loan of five lakh rupees with zero interest.",
    "Your electricity bill is overdue. Please make the payment immediately to prevent disconnection.",
    "Hi, I am calling from customer support. Did you request a password reset for your account?",
]

async def generate_clip(text, voice, filepath):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(filepath)

async def main():
    print("Generating fake audio clips...")
    count = 1
    # 6 voices * 6 phrases = 36 fake audio clips
    for v_idx, voice in enumerate(VOICES):
        for p_idx, text in enumerate(PHRASES):
            filename = f"fake_{count:03d}_{voice[:5]}.mp3"
            filepath = os.path.join(OUTPUT_DIR, filename)
            print(f"[{count}/36] Generating: {filename}")
            await generate_clip(text, voice, filepath)
            count += 1
            
    print(f"\nDone! 36 fake clips generated in: {OUTPUT_DIR}")

if __name__ == "__main__":
    asyncio.run(main())