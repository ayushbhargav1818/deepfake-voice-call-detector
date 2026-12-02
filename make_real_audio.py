import os
import requests
import librosa
import soundfile as sf
import numpy as np

OUTPUT_DIR = os.path.join("data", "raw", "real")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Standard open-source human speech benchmark recordings
URLS = [
    "https://raw.githubusercontent.com/voxserv/audio_quality_testing_samples/master/mono_44100/156550__acclivity__a-dream-within-a-dream.wav",
    "https://raw.githubusercontent.com/voxserv/audio_quality_testing_samples/master/mono_44100/127389__acclivity__thetimehascome.wav",
    "https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
]

def main():
    print("Downloading and processing real human voice clips...")
    sr = 16000
    clip_len = sr * 5  # 5-second segments
    all_segments = []

    for i, url in enumerate(URLS):
        print(f"[{i+1}/{len(URLS)}] Fetching real speech sample...")
        try:
            resp = requests.get(url, timeout=30)
            temp_path = f"temp_real_{i}.wav"
            with open(temp_path, "wb") as f:
                f.write(resp.content)

            # Load as 16kHz mono
            y, _ = librosa.load(temp_path, sr=sr, mono=True)
            if os.path.exists(temp_path):
                os.remove(temp_path)

            # Normalize amplitude
            peak = np.max(np.abs(y))
            if peak > 0:
                y = y / peak

            # Chop into 5-second clips
            for start in range(0, len(y), clip_len):
                seg = y[start:start + clip_len]
                if len(seg) >= clip_len:
                    all_segments.append(seg)
                elif len(seg) >= sr * 3:
                    seg = np.pad(seg, (0, clip_len - len(seg)))
                    all_segments.append(seg)
        except Exception as e:
            print(f"Warning: Could not fetch {url}: {e}")

    # Save exactly 36 clips to balance with 36 fake clips
    target_count = 36
    saved = 0
    for idx, seg in enumerate(all_segments[:target_count]):
        filename = f"real_{idx+1:03d}.wav"
        filepath = os.path.join(OUTPUT_DIR, filename)
        sf.write(filepath, seg, sr)
        saved += 1

    print(f"\nDone! Successfully created {saved} real audio clips in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()