from pathlib import Path
import pandas as pd
import torch
import torchaudio
import torch.nn.functional as F
import soundfile as sf

RAW_ROOT = Path("data/raw/UrbanSound8K")
CSV_PATH = RAW_ROOT / "metadata" / "UrbanSound8K.csv"
AUDIO_ROOT = RAW_ROOT / "audio"

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Audio params ---
TARGET_SR = 16000
DURATION_SEC = 4.0
NUM_SAMPLES = int(TARGET_SR * DURATION_SEC)

N_FFT = 1024 # delta f = 15.625 Hz at 16kHz (16000Hz/1024samples)
HOP_LENGTH = 320 # 20 ms at 16kHz (320samples*1sec/16000Hz)
N_MELS = 64

# final tensor shape: [numChannels, N_MELS, timeFrames] = [numChannels, 64, 200] (timeFrames = 4s*16000samples/320samples = 200)

# --- Transforms ---
mel = torchaudio.transforms.MelSpectrogram(
    sample_rate=TARGET_SR,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    power=2.0,  # power spectrogram
) #object, we are creating an instance of the MelSpectrogram class with the specified parameters


to_db = torchaudio.transforms.AmplitudeToDB(stype="power") # same

# IMPORTANT: to_dB is normalizing the dataset elemnt-wise. This means that each log-mel spectrogram will be normalized in a range [-inf dB, 0 dB]independently of the others. This is different from doing dataset-wise normalization, where we would compute the mean and std over the entire dataset and then normalize all samples using those values. This means that we are loosing track of the absolute amplitude of the signal e.g. jackhammer being very loud, air conditioner being quite low in volume, etc. If we wanted to keep that information, we should avoid using to_db and instead perform dataset-wise normalization after computing the log-mel spectrograms or define the highest loudness level manually like: 
'''
to_db = torchaudio.transforms.AmplitudeToDB(
    stype="power",
    top_db=80.0
)
'''

_resampler_cache = {}









def load_audio_fixed(path: Path) -> torch.Tensor:
    wav_np, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [T, C]
    wav = torch.from_numpy(wav_np).transpose(0, 1)  # -> [C, T]  # wav is in shape [numChannels, timeSamples], sr is an int

    # mono
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # resample
    if sr != TARGET_SR:
        if sr not in _resampler_cache:
            _resampler_cache[sr] = torchaudio.transforms.Resample(sr, TARGET_SR) #if we don't have instantiated a object Resample for this sr yet, we create it and store it in the cache
        wav = _resampler_cache[sr](wav)

    # pad/crop to fixed length
    T = wav.shape[1] #numSamples in the file
    if T < NUM_SAMPLES:
        wav = F.pad(wav, (0, NUM_SAMPLES - T)) #add zeroes at the end of signal to get it to length NUM_SAMPLES
    elif T > NUM_SAMPLES:
        start = (T - NUM_SAMPLES) // 2  # center crop (deterministic)
        wav = wav[:, start:start + NUM_SAMPLES] #crop the center part of the signal to get it to length NUM_SAMPLES

    return wav  # [1, NUM_SAMPLES]













def wav_to_logmel(wav: torch.Tensor) -> torch.Tensor:
    m = mel(wav)       # [1, n_mels, frames]
    m_db = to_db(m)    # log compression in dB
    return m_db













def main():
    df = pd.read_csv(CSV_PATH)
    records = []

    for _, row in df.iterrows():
        fold = int(row["fold"])
        name = row["slice_file_name"]
        class_id = int(row["classID"])
        class_name = row["class"]

        audio_path = AUDIO_ROOT / f"fold{fold}" / name
        if not audio_path.exists():
            continue

        wav = load_audio_fixed(audio_path)
        logmel = wav_to_logmel(wav)  # [1, n_mels, frames]

        # save log-mel tensor
        out_path = OUT_DIR / f"{fold}_{audio_path.stem}.pt"
        
        torch.save(
            {
                "mel": logmel.cpu(),
                "classID": int(class_id),
                "fold": int(fold),
            },
            out_path,
        )


    print(f"Saved {len(records)} log-mels to {OUT_DIR}")


if __name__ == "__main__":
    main()
