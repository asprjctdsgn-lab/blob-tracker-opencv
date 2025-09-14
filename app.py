import os
import subprocess
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
import cv2
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change in production!

UPLOAD_FOLDER = 'static/upload'
OUTPUT_FOLDER = 'static/output'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER


def make_even(n):
    """Ensure number is even (required by H.264)"""
    return n if n % 2 == 0 else n + 1


def detect_blobs(video_path, output_path):
    logger.info(f"Processing video: {video_path}")

    # Validate input file
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        logger.error("❌ Input video does not exist or is empty")
        raise Exception("Input video is invalid")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("❌ Could not open video file")
        raise Exception("Could not open video file")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Downscale to 720p max
    target_width = 1280
    target_height = 720
    if width > target_width or height > target_height:
        scale = min(target_width / width, target_height / height)
        target_width = int(width * scale)
        target_height = int(height * scale)

    # ✅ FORCE EVEN DIMENSIONS FOR H.264 COMPATIBILITY
    target_width = make_even(target_width)
    target_height = make_even(target_height)

    logger.info(f"⚠️ Downsampling to {target_width}x{target_height} (even dimensions)")

    # Create temporary video file (without audio)
    temp_video = os.path.join(OUTPUT_FOLDER, "temp_video.mp4")

    # Initialize VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video, fourcc, fps, (target_width, target_height))
    if not out.isOpened():
        logger.error("❌ Failed to initialize temporary video writer")
        raise Exception("Could not create temporary video file")

    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1000

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame if needed
        if frame.shape[1] != target_width or frame.shape[0] != target_height:
            frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

        fg_mask = bg_subtractor.apply(frame)

        # Clean noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # ✅ DRAW WHITE BOUNDING BOXES AND LABELS
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 300:  # Minimum blob size
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)   # White box
                cv2.putText(frame, f'{area:.0f}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)  # White text

        out.write(frame)
        frame_count += 1

        if frame_count % 100 == 0:
            logger.info(f"Processed {frame_count}/{total_frames} frames")

    cap.release()
    out.release()

    # Verify temp video was written properly
    if not os.path.exists(temp_video) or os.path.getsize(temp_video) == 0:
        logger.error("❌ Temporary video file is empty or missing")
        raise Exception("No frames were written to temporary video")

    logger.info(f"✅ Temp video saved: {temp_video} ({os.path.getsize(temp_video)} bytes)")

    # ✅ STEP 1: Extract audio from original video (if any)
    temp_audio = os.path.join(OUTPUT_FOLDER, "temp_audio.aac")
    audio_stream_exists = False

    try:
        # Check if video has audio stream
        probe_cmd = ['ffprobe', '-v', 'quiet', '-show_streams', '-select_streams', 'a', '-of', 'csv=p=0', video_path]
        result = subprocess.run(probe_cmd, capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            # Audio found
            logger.info("✅ Original video has audio track")
            extract_cmd = [
                'ffmpeg',
                '-i', video_path,
                '-vn',           # Skip video
                '-acodec', 'aac', # Encode audio to AAC
                '-y',            # Overwrite
                temp_audio
            ]
            subprocess.run(extract_cmd, check=True, capture_output=True)
            audio_stream_exists = True
            logger.info(f"✅ Audio extracted to: {temp_audio}")
        else:
            logger.info("⚠️ No audio track found in source video")
    except Exception as e:
        logger.warning(f"⚠️ Could not extract audio: {str(e)}")
        audio_stream_exists = False

    # ✅ STEP 2: Use FFmpeg to combine video + audio into final output
    # We'll use a TEMP OUTPUT FILE first, then rename to final
    final_temp = os.path.join(OUTPUT_FOLDER, "final_temp.mp4")

    # Build FFmpeg command
    ffmpeg_cmd = [
        'ffmpeg',
        '-i', temp_video,          # Input video with white blobs
        '-c:v', 'libx264',         # H.264 encoder
        '-crf', '23',              # Quality (medium)
        '-preset', 'fast',         # Speed vs size
        '-b:v', '1M',              # Bitrate: 1 Mbps → small file
        '-vf', f'scale={target_width}:{target_height}',  # Ensure scaling (redundant but safe)
        '-r', str(fps),            # Preserve original FPS
        '-y',                      # Overwrite
        final_temp                 # Output
    ]

    # Add audio if available
    if audio_stream_exists and os.path.exists(temp_audio):
        ffmpeg_cmd.insert(1, '-i')       # Insert second input
        ffmpeg_cmd.insert(2, temp_audio)
        ffmpeg_cmd.extend(['-c:a', 'aac'])      # Encode audio
        ffmpeg_cmd.extend(['-map', '0:v'])      # Map video from first input
        ffmpeg_cmd.extend(['-map', '1:a'])      # Map audio from second input
        logger.info("🎵 Adding audio track to final output")
    else:
        logger.info("🔇 No audio — output will be silent (but valid)")

    # Log full command for debugging
    logger.info(f"🎬 Running FFmpeg: {' '.join(ffmpeg_cmd)}")

    # Execute FFmpeg
    try:
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            logger.error(f"❌ FFmpeg failed with code {result.returncode}")
            logger.error(f"stderr: {result.stderr}")
            raise Exception(f"FFmpeg encoding failed:\n{result.stderr}")
        else:
            final_size = os.path.getsize(final_temp)
            logger.info(f"✅ Final video created: {final_temp} ({final_size / (1024*1024):.2f} MB)")
    except subprocess.TimeoutExpired:
        logger.error("❌ FFmpeg process timed out after 120 seconds")
        raise Exception("FFmpeg took too long — video may be too large.")
    except FileNotFoundError:
        logger.error("❌ FFmpeg not found. Make sure it's installed and in PATH.")
        raise Exception("FFmpeg is not installed on this system.")
    except Exception as e:
        logger.error(f"❌ Unexpected error: {str(e)}")
        raise Exception(f"FFmpeg encoding failed: {str(e)}")

    # ✅ STEP 3: Move final_temp to output_path (overwrite if exists)
    if os.path.exists(output_path):
        os.remove(output_path)
    os.rename(final_temp, output_path)
    logger.info(f"✅ Final video moved to: {output_path}")

    # ✅ Cleanup temporary files
    if os.path.exists(temp_video):
        os.remove(temp_video)
        logger.info("🗑️ Deleted temp_video.mp4")
    if audio_stream_exists and os.path.exists(temp_audio):
        os.remove(temp_audio)
        logger.info("🗑️ Deleted temp_audio.aac")


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        flash('No file part', 'error')
        return redirect(request.url)

    file = request.files['video']
    if file.filename == '':
        flash('No selected file', 'error')
        return redirect(request.url)

    if file:
        filename = "uploaded_video.mp4"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        logger.info(f"📁 Uploaded file saved to: {filepath}")

        output_filename = "tracked_output.mp4"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

        try:
            detect_blobs(filepath, output_path)

            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                flash('✅ Blob tracking completed with audio and white blobs!', 'message')
                return redirect(url_for('result', filename=output_filename))
            else:
                flash('❌ Output file is empty or missing.', 'error')
                return redirect('/')

        except Exception as e:
            logger.error(f"❌ Processing failed: {str(e)}")
            flash(f'❌ Error: {str(e)}', 'error')
            return redirect('/')


@app.route('/result/<filename>')
def result(filename):
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if not os.path.exists(output_path):
        flash('❌ Result video not found. Try uploading again.', 'error')
        return redirect('/')

    file_size_mb = round(os.path.getsize(output_path) / (1024 * 1024), 2)
    return render_template('result.html', filename=filename, filesize=file_size_mb)


@app.route('/static/output/<filename>')
def serve_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)