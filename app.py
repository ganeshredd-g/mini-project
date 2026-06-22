import os
import time
import uuid
import threading
from flask import Flask, render_template, request, redirect, url_for, jsonify, Response, send_from_directory
from werkzeug.utils import secure_filename

# Import background processing engines from engine.py
from engine import (
    JOBS,
    JOBS_LOCK,
    process_missing_person,
    process_weapon_detection,
    process_emotion_detection
)

app = Flask(__name__)

# Configure upload and output folders
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
RESULTS_FOLDER = 'results'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER

# Max file size: 100MB
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# Allowed file extensions
ALLOWED_IMAGES = {'png', 'jpg', 'jpeg'}
ALLOWED_VIDEOS = {'mp4', 'avi', 'mov'}

def allowed_file(filename, allowed_set):
    """
    Checks if a file extension is in the allowed set.
    """
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set


@app.route('/')
def index():
    """
    Home page containing project overview and module selection cards.
    """
    return render_template('index.html')


@app.route('/missing')
def missing_person_module():
    """
    Module 1: Missing Person Detection upload interface.
    """
    return render_template('module_missing.html')


@app.route('/weapon')
def weapon_detection_module():
    """
    Module 2: Weapon Detection upload interface.
    """
    return render_template('module_weapon.html')


@app.route('/emotion')
def emotion_detection_module():
    """
    Module 3: Face Emotion Detection upload interface.
    """
    return render_template('module_emotion.html')


@app.route('/upload/<module_type>', methods=['POST'])
def handle_upload(module_type):
    """
    Handles file upload validation, stores files in uploads/,
    initializes the job state, and kicks off background processing.
    """
    if module_type not in ['missing', 'weapon', 'emotion']:
        return "Invalid module type", 400
        
    job_id = uuid.uuid4().hex
    video_paths = []
    ref_paths = []
    
    # 1. Process Video Uploads (Common to all modules)
    if 'videos' not in request.files:
        return jsonify({'error': 'No video files uploaded'}), 400
        
    uploaded_videos = request.files.getlist('videos')
    # Filter out empty files
    uploaded_videos = [f for f in uploaded_videos if f.filename != '']
    
    if not uploaded_videos:
        return jsonify({'error': 'No video files uploaded'}), 400
        
    if len(uploaded_videos) > 5:
        return jsonify({'error': 'You can upload up to 5 videos only'}), 400
        
    for video in uploaded_videos:
        if not allowed_file(video.filename, ALLOWED_VIDEOS):
            return jsonify({'error': f'Invalid video file type: {video.filename}. Only mp4, avi, and mov are supported.'}), 400
            
        filename = f"{job_id}_{secure_filename(video.filename)}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        video.save(filepath)
        video_paths.append(filepath)
        
    # 2. Process Reference Image Uploads (Module 1 & 3)
    if module_type in ['missing', 'emotion']:
        img_field_name = 'ref_images' if module_type == 'missing' else 'target_images'
        
        if img_field_name not in request.files:
            return jsonify({'error': 'No reference images uploaded'}), 400
            
        uploaded_images = request.files.getlist(img_field_name)
        uploaded_images = [f for f in uploaded_images if f.filename != '']
        
        if not uploaded_images:
            return jsonify({'error': 'No reference images uploaded'}), 400
            
        if len(uploaded_images) > 5:
            return jsonify({'error': 'You can upload up to 5 reference images only'}), 400
            
        for img in uploaded_images:
            if not allowed_file(img.filename, ALLOWED_IMAGES):
                return jsonify({'error': f'Invalid image file type: {img.filename}. Only jpg, jpeg, and png are supported.'}), 400
                
            filename = f"{job_id}_{secure_filename(img.filename)}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            img.save(filepath)
            ref_paths.append(filepath)
            
    # 3. Initialize Job State
    with JOBS_LOCK:
        JOBS[job_id] = {
            'status': 'processing',
            'progress': 0,
            'module': module_type,
            'current_video_index': 0,
            'total_videos': len(video_paths),
            'videos': [
                {
                    'original_name': os.path.basename(p).split('_', 1)[1] if '_' in os.path.basename(p) else os.path.basename(p),
                    'status': 'pending',
                    'total_frames': 0,
                    'processed_frames': 0,
                    'detections_count': 0,
                    'screenshots': [],
                    'output_path': '',
                } for p in video_paths
            ],
            'error_message': None
        }
        
    # 4. Start Background Thread for Processing
    if module_type == 'missing':
        thread = threading.Thread(
            target=process_missing_person,
            args=(job_id, video_paths, ref_paths)
        )
    elif module_type == 'weapon':
        demo_mode = 'demo_mode' in request.form
        thread = threading.Thread(
            target=process_weapon_detection,
            args=(job_id, video_paths, demo_mode)
        )
    else:  # emotion
        thread = threading.Thread(
            target=process_emotion_detection,
            args=(job_id, video_paths, ref_paths)
        )
        
    thread.daemon = True
    thread.start()
    
    return redirect(url_for('job_status_page', job_id=job_id))


@app.route('/job/<job_id>')
def job_status_page(job_id):
    """
    Displays status logs and progress indicators for the active job.
    """
    with JOBS_LOCK:
        if job_id not in JOBS:
            return "Job not found", 404
        module = JOBS[job_id]['module']
        
    # Set titles and color scheme based on module
    module_titles = {
        'missing': 'Missing Person Detection',
        'weapon': 'Weapon Detection',
        'emotion': 'Face Emotion Detection'
    }
    module_theme = {
        'missing': 'success',
        'weapon': 'danger',
        'emotion': 'primary'
    }
    
    return render_template(
        'processing.html',
        job_id=job_id,
        module_title=module_titles[module],
        theme=module_theme[module]
    )


@app.route('/job/<job_id>/progress')
def job_progress_stream(job_id):
    """
    Server-Sent Events (SSE) endpoint to stream progress in real-time.
    """
    def event_stream():
        import json
        while True:
            time_to_wait = 0.5
            with JOBS_LOCK:
                if job_id not in JOBS:
                    yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                    break
                job_data = JOBS[job_id]
                yield f"data: {json.dumps(job_data)}\n\n"
                
                if job_data['status'] in ['completed', 'failed']:
                    break
            time.sleep(time_to_wait)
            
    return Response(event_stream(), mimetype='text/event-stream')


@app.route('/job/<job_id>/results')
def job_results_page(job_id):
    """
    Displays the analysis dashboard with video playback and screenshots.
    """
    with JOBS_LOCK:
        if job_id not in JOBS:
            return "Job not found", 404
        job_data = JOBS[job_id].copy()
        
    if job_data['status'] == 'failed':
        return render_template('error.html', error=job_data['error_message'])
        
    module_titles = {
        'missing': 'Missing Person Detection Results',
        'weapon': 'Weapon Detection Results',
        'emotion': 'Face Emotion Detection Results'
    }
    module_theme = {
        'missing': 'success',
        'weapon': 'danger',
        'emotion': 'primary'
    }
    
    # Calculate summary statistics across all videos in the job
    total_processed_frames = sum(v['processed_frames'] for v in job_data['videos'])
    total_detections = sum(v['detections_count'] for v in job_data['videos'])
    
    return render_template(
        'results.html',
        job_id=job_id,
        job_data=job_data,
        module_title=module_titles[job_data['module']],
        theme=module_theme[job_data['module']],
        total_frames=total_processed_frames,
        total_detections=total_detections
    )


@app.route('/outputs/<path:filename>')
def download_output_video(filename):
    """
    Serves a processed video file.
    """
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename, as_attachment=True)


@app.route('/outputs/play/<path:filename>')
def play_output_video(filename):
    """
    Streams the output video directly inside the browser player.
    """
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)


@app.route('/results/<path:filename>')
def download_screenshot(filename):
    """
    Serves a detection screenshot.
    """
    return send_from_directory(app.config['RESULTS_FOLDER'], filename, as_attachment=True)


@app.route('/results/view/<path:filename>')
def view_screenshot(filename):
    """
    Serves the screenshot to display inline in the web application gallery.
    """
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)


@app.errorhandler(413)
def request_entity_too_large(error):
    """
    Handles file upload exceeding limits.
    """
    return jsonify({'error': 'Uploaded files exceed the 100MB limit.'}), 413


if __name__ == '__main__':
    # Make sure required directories exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    print("[*] Starting AI powered CCTV Public Safety Monitoring at http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True)
