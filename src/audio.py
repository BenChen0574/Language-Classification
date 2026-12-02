# TODO: add audio processing functions for frequency conversion

import numpy as np
import librosa

#sample rate
SR = 16000

def load_audio(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)

    audio, _ = librosa.effects.trim(audio, top_db=30)
    return audio

def crop(audio, max_seconds=10, random=False):
    max_samples = max_seconds * SR
    if len(audio) <= max_samples:
        return audio

    if random:
        start = np.random.randint(0, len(audio) - max_samples+1)
    else:
        start = (len(audio) - max_samples)//2
    return audio[start:start+max_samples]
        