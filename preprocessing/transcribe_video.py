import argparse
import whisperx
import json
import torch
from pathlib import Path
import subprocess, tempfile
import gc

def get_whisperx_segments(audio_file, model, device="cpu", batch_size=16):
    audio = whisperx.load_audio(audio_file)
    result = model.transcribe(audio, batch_size=batch_size)
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
    # diarize_segments = diarize_model(audio)
    # result = whisperx.assign_word_speakers(diarize_segments, result)
    gc.collect()
    torch.cuda.empty_cache()
    return result['segments']

def main():
    parser = argparse.ArgumentParser(description='Transcribe a single video file using WhisperX.')
    parser.add_argument('--video', type=Path, required=True, help='Path to the input video file.')
    parser.add_argument('--output_path', type=Path, default='output', help='Path for the directory that will hold the output JSON transcript (default: <video_name>_transcripts.json next to the video).')
    args = parser.parse_args()

    video_path = args.video
    video_name = video_path.stem.replace(' ', '_')
    output_file = args.output_path / f"{video_name}_transcripts.json"
    # create output dir if it doesn't exist
    output_file.parent.mkdir(parents=True, exist_ok=True)

    ### Load models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Use "int8" if CPU-only
    compute_type = "float16"
    
    print(f"Loading models to device: {device}")
    
    # Load Whisper model
    model = whisperx.load_model(
        "large-v2",
        device=device,
        compute_type=compute_type,
        language='en'
    )
    
    # # Load Diarization model
    # diarize_model = whisperx.diarize.DiarizationPipeline(use_auth_token=True, device=device)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "temp_audio.mp3"
            # Extract audio to a temporary MP3
            subprocess.run([
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                "-i", str(video_path), "-vn", "-acodec", "libmp3lame", "-q:a", "2", str(mp3_path)
            ], check=True)
        
            # ---  get the transcripts from the temporary MP3
            annotated_segments = get_whisperx_segments(mp3_path, model, device)
            # - - - - - - - - - - - - - - - - - - - - - - - - - 
        # adds an 'index' field to each segment for easier reference later
        for i, segment in enumerate(annotated_segments):
            segment['index'] = i + 1
        # Save trx in output file
        json.dump(annotated_segments, open(output_file, 'w'), indent=2)
        print(f"Transcript saved to {output_file}")
    except Exception as e:
        print(f'Error processing {video_path}: {e}')
    
if __name__=='__main__':
    main()