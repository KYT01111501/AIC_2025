import codecs
import os
import subprocess

import whisperx
from tqdm import tqdm

from legacy import helpers
from legacy.helpers import get_logger
from load_all_video_keyframes_info import load_all_video_keyframes_info

logger = get_logger()

os.makedirs("./data-staging/audio", exist_ok=True)
os.makedirs("./data-staging/audio-chunk-timestamps", exist_ok=True)
os.makedirs("./data-staging/transcripts", exist_ok=True)
# if is_on_cpu():
batch_size = 4
whisperx_model = whisperx.load_model(
    "base", device="cpu", compute_type="int8", language="vi"
)
# else:
    # batch_size = 16  # reduce if low on GPU mem
    # whisperx_model = whisperx.load_model(
    #     "large-v2", "cuda", compute_type="float16", language="vi"
    # )

def extract_audio(video_path, audio_path):
    """
    Dùng ffmpeg tách âm thanh từ video sang wav 16kHz mono.
    """
    if not os.path.exists(audio_path):
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-ar", "16000", "-ac", "1", audio_path
        ]
        logger.info(f"extracting audio: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    else:
        logger.info(f"audio already exists: {audio_path}")


def whisperx_speech_to_text(audio_path, video_path, transcript_path):
    audio = whisperx.load_audio(audio_path)
    result = whisperx_model.transcribe(
        audio, batch_size=batch_size, print_progress=True
    )
    text = ""
    vid_name = os.path.basename(video_path)[:-4]
    with open(f"./data-staging/audio-chunk-timestamps/{vid_name}.csv", "w") as ts_file:
        ts_file.write("start_time,end_time\n")
        for v in result["segments"]:
            #debug
            # print("\n" + v["text"].strip() + "\n") 
            text += v["text"].strip()
            text += "\n"
            ts_file.write(f"""{v["start"]},{v["end"]}\n""")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(text)
    # print(text)

    # 2. Align whisper output
    # model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    # result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
    # print(result["segments"])  # after alignment

    # with open(transcript_path, "w") as f:
    #     f.write(text)


if __name__ == "__main__":
    all_video, video_keyframe_dict = load_all_video_keyframes_info()
    for v in all_video:
        audio_path = f"./data-staging/audio/{v}.wav"
        video_path = f"./source/video/{v}.mp4"
        transcript_path = f"./data-staging/transcripts/{v}.txt"

        extract_audio(video_path, audio_path)

        logger.info(f"running speed to text from {audio_path} to {transcript_path} ...")
        whisperx_speech_to_text(audio_path, video_path, transcript_path)
        
    # v = "L30_V005"
    # audio_path = f"./data-staging/audio/{v}.wav"
    # video_path = f"./source/video/{v}.mp4"
    # transcript_path = f"./data-staging/transcripts/{v}.txt"

    # extract_audio(video_path, audio_path)
    
    # logger.info(f"running speech to text from {audio_path} to {transcript_path} ...")
    # whisperx_speech_to_text(audio_path, video_path, transcript_path)
