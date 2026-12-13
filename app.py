import os
import subprocess
import tempfile
import imageio_ffmpeg
import numpy as np
import streamlit as st
from faster_whisper import WhisperModel

st.set_page_config(page_title="Audio & Video Transcriber", layout="wide")
st.title("Audio & Video Transcriber")

# Sidebar settings
with st.sidebar:
    st.header("Settings")
    model_size = st.selectbox(
        "Whisper Model Size",
        options=["tiny", "base", "small"],
        index=1,
        help="Use 'tiny' or 'base' on Streamlit Cloud to stay within the 1 GB RAM limit."
    )
    use_vad = st.checkbox(
        "Skip Silence (VAD Filter)",
        value=True,
        help="Speeds up transcription on long recordings by filtering out silence."
    )
    include_timestamps = st.checkbox("Show Timestamps", value=True)

@st.cache_resource
def load_model(size: str):
    return WhisperModel(size, device="cpu", compute_type="int8")

def load_audio_ffmpeg(file_path: str, sr: int = 16000) -> np.ndarray:
    """Decode any audio/video file to 16kHz mono float32 PCM via bundled ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-nostdin", "-threads", "0",
        "-i", file_path,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr),
        "-"
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

def format_timestamp(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}".replace(".", ",")

uploaded_file = st.file_uploader(
    "Upload an audio or video file (.m4a, .mp4, .mp3, .wav)",
    type=["m4a", "mp4", "mp3", "wav", "ogg"]
)

if uploaded_file is not None:
    file_size_mb = uploaded_file.size / (1024 * 1024)
    st.info(f"**File:** {uploaded_file.name} ({file_size_mb:.1f} MB)")
    st.audio(uploaded_file)

    if st.button("Transcribe", type="primary"):
        model = load_model(model_size)
        suffix = os.path.splitext(uploaded_file.name)[1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name

        try:
            with st.spinner("Decoding audio..."):
                audio_array = load_audio_ffmpeg(tmp_path)

            segments, info = model.transcribe(audio_array, vad_filter=use_vad)
            st.caption(
                f"Detected language: **{info.language}** "
                f"({info.language_probability:.0%} confidence) | "
                f"Duration: **{info.duration / 60:.1f} min**"
            )

            progress_bar = st.progress(0.0, text="Transcribing...")
            live_output = st.empty()

            plain_lines = []
            srt_blocks = []

            for idx, segment in enumerate(segments, start=1):
                text = segment.text.strip()
                plain_lines.append(text)

                start_ts = format_timestamp(segment.start)
                end_ts = format_timestamp(segment.end)
                srt_blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{text}\n")

                if info.duration > 0:
                    pct = min(segment.end / info.duration, 1.0)
                    progress_bar.progress(pct, text=f"Transcribing... {pct:.0%}")

                if include_timestamps:
                    display_text = "\n\n".join(
                        f"**[{b.splitlines()[1].split(' --> ')[0]}]** {b.splitlines()[2]}"
                        for b in srt_blocks
                    )
                else:
                    display_text = " ".join(plain_lines)

                live_output.markdown(display_text)

            progress_bar.progress(1.0, text="Transcription complete!")

            col1, col2 = st.columns(2)
            base_name = os.path.splitext(uploaded_file.name)[0]

            with col1:
                st.download_button(
                    label="Download Plain Text (.txt)",
                    data=" ".join(plain_lines),
                    file_name=f"{base_name}_transcript.txt",
                    mime="text/plain"
                )
            with col2:
                st.download_button(
                    label="Download Subtitles (.srt)",
                    data="\n".join(srt_blocks),
                    file_name=f"{base_name}_subtitles.srt",
                    mime="text/plain"
                )

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
