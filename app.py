import os
import tempfile
import streamlit as st
from faster_whisper import WhisperModel

st.set_page_config(page_title="Audio & Video Transcriber", layout="wide")
st.title("Audio & Video Transcriber")

# Sidebar settings
with st.sidebar:
    st.header("Settings")
    model_size = st.selectbox(
        "Whisper Model Size",
        options=["tiny", "base", "small", "medium", "large-v3"],
        index=1,
        help="Larger models are more accurate but take longer on CPU."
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

        # Write uploaded bytes to a temporary file so FFmpeg can stream it from disk
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name

        try:
            segments, info = model.transcribe(tmp_path, vad_filter=use_vad)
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

                # Update progress bar based on audio timestamp
                if info.duration > 0:
                    pct = min(segment.end / info.duration, 1.0)
                    progress_bar.progress(pct, text=f"Transcribing... {pct:.0%}")

                # Stream live transcript in UI
                if include_timestamps:
                    display_text = "\n\n".join(
                        f"**[{b.splitlines()[1].split(' --> ')[0]}]** {b.splitlines()[2]}"
                        for b in srt_blocks
                    )
                else:
                    display_text = " ".join(plain_lines)

                live_output.markdown(display_text)

            progress_bar.progress(1.0, text="Transcription complete!")

            # Download buttons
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
