"""
Mapping Module: Maps fingertip coordinates to piano keys.

This module takes detected fingertip positions and determines which piano key
was pressed based on the calibrated key regions.
"""

import numpy as np
import cv2
import os

# Audio imports
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("[WARNING] pygame not installed. Audio playback will be disabled.")
    print("          Install with: pip install pygame")


def load_key_regions(key_regions_path='keys/key_regions.npy', black_key_regions_path='keys/black_key_regions.npy'):
    """
    Load the pre-calibrated key regions from disk.
    
    Args:
        key_regions_path: Path to white key regions file
        black_key_regions_path: Path to black key regions file
        
    Returns:
        tuple: (white_key_regions, black_key_regions)
               Each region is typically [x, y, width, height]
    """
    try:
        white_keys = np.load(key_regions_path, allow_pickle=True)
        black_keys = np.load(black_key_regions_path, allow_pickle=True) if black_key_regions_path else None
        return white_keys, black_keys
    except FileNotFoundError as e:
        print(f"ERROR: Could not load key regions: {e}")
        return None, None


def point_in_rect(point, rect):
    """
    Check if a point (x, y) is inside a rectangle.
    
    Args:
        point: Tuple (x, y)
        rect: Rectangle as [x, y, width, height] or [x1, y1, x2, y2]
        
    Returns:
        bool: True if point is inside rectangle
    """
    px, py = point
    
    if len(rect) == 4:
        x, y, w, h = rect
        return x <= px <= (x + w) and y <= py <= (y + h)
    
    return False


def map_to_key(fingertip_coords, white_key_regions, black_key_regions=None):
    """
    Map a fingertip coordinate to the corresponding piano key.
    
    Priority: Check black keys first (they're on top), then white keys.
    
    Args:
        fingertip_coords: Tuple (x, y) of fingertip position in flat piano space
        white_key_regions: Array of white key regions
        black_key_regions: Array of black key regions (optional)
        
    Returns:
        tuple: (key_index, key_type) where key_type is 'white' or 'black'
               Returns (None, None) if no key found
    """
    if fingertip_coords is None:
        return None, None
    
    fx, fy = fingertip_coords
    
    # Check black keys first (they're on top/in front)
    if black_key_regions is not None:
        for i, black_key in enumerate(black_key_regions):
            if point_in_rect((fx, fy), black_key):
                return i, 'black'
    
    # Check white keys
    if white_key_regions is not None:
        for i, white_key in enumerate(white_key_regions):
            if point_in_rect((fx, fy), white_key):
                return i, 'white'
    
    return None, None


def get_note_name(key_index, key_type, start_note='C'):
    """
    Convert key index to musical note name.
    
    For a 13-key layout: 8 white keys (Do-Re-Mi-Fa-Sol-La-Si-Do) + 5 black keys
    Keys are indexed in reverse order (right to left from player's view)
    
    Args:
        key_index: Index of the key
        key_type: 'white' or 'black'
        start_note: The starting note (default 'C')
        
    Returns:
        str: Note name like 'Do', 'Re', 'Mi', 'Fa', 'Sol', 'La', 'Si', 'Do', etc.
    """
    # 8 white keys reversed: Do'(upper), Si, La, Sol, Fa, Mi, Re, Do(lower)
    white_notes = ['Do', 'Si', 'La', 'Sol', 'Fa', 'Mi', 'Re', 'Do']
    
    # 5 black keys reversed: La#, Sol#, Fa#, Re#, Do#
    black_notes = ['La#', 'Sol#', 'Fa#', 'Re#', 'Do#']
    
    if key_type == 'white':
        # For 8 white keys (includes upper octave Do)
        if key_index < len(white_notes):
            note = white_notes[key_index]
            # Label the upper octave Do (at index 0)
            if key_index == 0:
                return f"{note}'"  # Do' for upper octave
            return note
        else:
            # Handle multiple octaves if needed
            octave = (key_index // 7) + 1
            note_index = key_index % 7
            return f"{white_notes[note_index]}{octave}"
    
    elif key_type == 'black':
        # 5 black keys in one octave
        if key_index < len(black_notes):
            return black_notes[key_index]
        else:
            # Handle multiple octaves if needed
            octave = (key_index // len(black_notes)) + 1
            local_index = key_index % len(black_notes)
            return f"{black_notes[local_index]}{octave}"
    
    return "Unknown"


def visualize_key_regions(image, white_key_regions, black_key_regions=None, 
                         detected_key=None, detected_type=None):
    """
    Draw key regions on an image for visualization.
    
    Args:
        image: Input image (color or grayscale)
        white_key_regions: Array of white key regions
        black_key_regions: Array of black key regions (optional)
        detected_key: Index of detected key to highlight (optional)
        detected_type: Type of detected key ('white' or 'black')
        
    Returns:
        np.ndarray: Image with drawn key regions
    """
    # Convert to color if grayscale
    if len(image.shape) == 2:
        vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis_image = image.copy()
    
    # Draw white keys
    if white_key_regions is not None:
        for i, region in enumerate(white_key_regions):
            x, y, w, h = region
            color = (0, 255, 0) if (i == detected_key and detected_type == 'white') else (255, 255, 255)
            thickness = 3 if (i == detected_key and detected_type == 'white') else 2
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, thickness)
            
            # Label the key
            label = f"W{i}"
            cv2.putText(vis_image, label, (x + 5, y + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Draw black keys
    if black_key_regions is not None:
        for i, region in enumerate(black_key_regions):
            x, y, w, h = region
            color = (0, 0, 255) if (i == detected_key and detected_type == 'black') else (128, 128, 128)
            thickness = 3 if (i == detected_key and detected_type == 'black') else 2
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, thickness)
            
            # Label the key
            label = f"B{i}"
            cv2.putText(vis_image, label, (x + 5, y + 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    return vis_image


def map_fingertip_to_note(fingertip_coords, key_regions_path='keys/key_regions.npy', 
                          black_key_regions_path='keys/black_key_regions.npy'):
    """
    Complete pipeline: Load regions, map coordinate to key, and return note name.
    
    Args:
        fingertip_coords: Tuple (x, y) of fingertip position
        key_regions_path: Path to white key regions
        black_key_regions_path: Path to black key regions
        
    Returns:
        tuple: (key_index, key_type, note_name)
               Returns (None, None, None) if no key found
    """
    # Load key regions
    white_keys, black_keys = load_key_regions(key_regions_path, black_key_regions_path)
    
    if white_keys is None:
        return None, None, None
    
    # Map to key
    key_index, key_type = map_to_key(fingertip_coords, white_keys, black_keys)
    
    if key_index is None:
        return None, None, None
    
    # Get note name
    note_name = get_note_name(key_index, key_type)
    
    return key_index, key_type, note_name


# =============================================================================
# AUDIO PLAYBACK FUNCTIONS
# =============================================================================

# Initialize pygame mixer once
_mixer_initialized = False

def init_audio():
    """Initialize pygame mixer for audio playback."""
    global _mixer_initialized
    if PYGAME_AVAILABLE and not _mixer_initialized:
        try:
            pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            _mixer_initialized = True
            return True
        except Exception as e:
            print(f"[ERROR] Could not initialize audio: {e}")
            return False
    return _mixer_initialized


def get_note_frequency(note_name, octave=4):
    """
    Get frequency in Hz for a musical note.
    
    Args:
        note_name: Note name like 'C', 'C#', 'D', 'Do', etc.
        octave: Octave number (default 4, middle octave)
        
    Returns:
        float: Frequency in Hz
    """
    # Map note names to semitones from C
    note_map = {
        'C': 0, 'Do': 0,
        'C#': 1, 'Do#': 1, 'Db': 1, 'Reb': 1,
        'D': 2, 'Re': 2,
        'D#': 3, 'Re#': 3, 'Eb': 3, 'Mib': 3,
        'E': 4, 'Mi': 4,
        'F': 5, 'Fa': 5,
        'F#': 6, 'Fa#': 6, 'Gb': 6, 'Solb': 6,
        'G': 7, 'Sol': 7,
        'G#': 8, 'Sol#': 8, 'Ab': 8, 'Lab': 8,
        'A': 9, 'La': 9,
        'A#': 10, 'La#': 10, 'Bb': 10, 'Sib': 10,
        'B': 11, 'Si': 11,
    }
    
    # Extract base note (remove octave number if present)
    base_note = ''.join(c for c in note_name if not c.isdigit()).strip()
    
    # Try to extract octave from note name
    octave_str = ''.join(c for c in note_name if c.isdigit())
    if octave_str:
        octave = int(octave_str)
    
    if base_note not in note_map:
        print(f"[WARNING] Unknown note: {note_name}, using C4")
        base_note = 'C'
    
    # Calculate frequency using equal temperament
    # A4 = 440 Hz is the reference
    semitones_from_a4 = note_map[base_note] - 9 + (octave - 4) * 12
    frequency = 440.0 * (2 ** (semitones_from_a4 / 12.0))
    
    return frequency


def generate_piano_tone(frequency, duration=0.5, sample_rate=22050, volume=0.3):
    """
    Generate a piano-like tone using multiple harmonics.
    
    Args:
        frequency: Fundamental frequency in Hz
        duration: Duration in seconds
        sample_rate: Sample rate in Hz
        volume: Volume (0.0 to 1.0)
        
    Returns:
        numpy.ndarray: Audio samples
    """
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    
    # Piano tone has multiple harmonics with decreasing amplitudes
    # Fundamental + harmonics create a richer sound
    wave = np.zeros_like(t)
    
    # Add harmonics (overtones)
    harmonics = [
        (1.0, 1.0),    # Fundamental
        (2.0, 0.5),    # 2nd harmonic
        (3.0, 0.25),   # 3rd harmonic
        (4.0, 0.15),   # 4th harmonic
        (5.0, 0.1),    # 5th harmonic
        (6.0, 0.05),   # 6th harmonic
    ]
    
    for harmonic_num, amplitude in harmonics:
        wave += amplitude * np.sin(2 * np.pi * frequency * harmonic_num * t)
    
    # Normalize
    wave = wave / np.max(np.abs(wave))
    
    # Apply envelope (ADSR - simplified)
    # Attack: 0.01s, Decay: 0.1s, Sustain: until 80% of duration, Release: rest
    attack_samples = int(0.01 * sample_rate)
    decay_samples = int(0.1 * sample_rate)
    release_start = int(0.8 * len(wave))
    
    envelope = np.ones_like(wave)
    
    # Attack
    if attack_samples > 0:
        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
    
    # Decay
    if decay_samples > 0:
        envelope[attack_samples:attack_samples + decay_samples] = np.linspace(1, 0.7, decay_samples)
    
    # Release
    release_samples = len(wave) - release_start
    if release_samples > 0:
        envelope[release_start:] = np.linspace(0.7, 0, release_samples)
    
    wave = wave * envelope * volume
    
    # Convert to 16-bit stereo
    wave = np.int16(wave * 32767)
    stereo_wave = np.repeat(wave.reshape(-1, 1), 2, axis=1)
    
    return stereo_wave


def play_note(note_name, duration=0.5, volume=0.3, blocking=False):
    """
    Play a musical note.
    
    Args:
        note_name: Note name like 'C', 'D#', 'E4', 'Fa', 'Sol#', etc.
        duration: Duration in seconds
        volume: Volume (0.0 to 1.0)
        blocking: If True, wait until sound finishes playing
        
    Returns:
        bool: True if sound played successfully
    """
    if not PYGAME_AVAILABLE:
        return False
    
    if not init_audio():
        return False
    
    try:
        # Get frequency for the note
        frequency = get_note_frequency(note_name)
        
        # Generate the tone
        audio_data = generate_piano_tone(frequency, duration, volume=volume)
        
        # Create sound object
        sound = pygame.sndarray.make_sound(audio_data)
        
        # Play sound
        sound.play()
        
        if blocking:
            pygame.time.wait(int(duration * 1000))
        
        print(f"[AUDIO] Playing note: {note_name} ({frequency:.2f} Hz)")
        return True
        
    except Exception as e:
        print(f"[ERROR] Could not play note {note_name}: {e}")
        return False


def play_note_from_file(note_name, audio_folder='audio'):
    """
    Play a note from a pre-recorded audio file.
    
    Args:
        note_name: Note name (will look for audio_folder/note_name.wav)
        audio_folder: Folder containing audio files
        
    Returns:
        bool: True if sound played successfully
    """
    if not PYGAME_AVAILABLE:
        return False
    
    if not init_audio():
        return False
    
    # Map note names to file names (solfège lowercase)
    note_to_file = {
        'C': 'do', 'Do': 'do',
        'C#': 'do-sharp', 'Do#': 'do-sharp',
        'D': 're', 'Re': 're',
        'D#': 're sharp', 'Re#': 're sharp',
        'E': 'mi', 'Mi': 'mi',
        'F': 'fa', 'Fa': 'fa',
        'F#': 'fa sharp', 'Fa#': 'fa sharp',
        'G': 'sol', 'Sol': 'sol',
        'G#': 'sol sharp', 'Sol#': 'sol sharp',
        'A': 'la', 'La': 'la',
        'A#': 'la sharp', 'La#': 'la sharp',
        'B': 'si', 'Si': 'si',
    }
    
    # Clean note name (remove octave numbers)
    clean_note = ''.join(c for c in note_name if not c.isdigit()).strip()
    
    # Get the file name
    file_name = note_to_file.get(clean_note, clean_note.lower())
    
    # Try different file extensions
    extensions = ['.wav', '.mp3', '.ogg']
    audio_path = None
    
    for ext in extensions:
        path = os.path.join(audio_folder, f"{file_name}{ext}")
        if os.path.exists(path):
            audio_path = path
            break
    
    if audio_path is None:
        print(f"[WARNING] Audio file not found for note: {note_name} (tried: {file_name})")
        return False
    
    try:
        sound = pygame.mixer.Sound(audio_path)
        sound.play()
        print(f"[AUDIO] Playing note from file: {audio_path}")
        return True
    except Exception as e:
        print(f"[ERROR] Could not play audio file {audio_path}: {e}")
        return False


def play_note_smart(note_name, duration=0.5, volume=0.3, audio_folder='audio'):
    """
    Play a note - tries file-based audio first, falls back to synthesized.
    
    Args:
        note_name: Note name like 'C', 'D#', 'Fa', 'Sol#', etc.
        duration: Duration in seconds (for synthesized fallback)
        volume: Volume (0.0 to 1.0)
        audio_folder: Folder containing audio files
        
    Returns:
        bool: True if sound played successfully
    """
    # Try to play from file first
    if play_note_from_file(note_name, audio_folder):
        return True
    
    # Fall back to synthesized audio
    print(f"[INFO] Using synthesized audio for {note_name}")
    return play_note(note_name, duration, volume)
