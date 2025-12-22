import numpy as np
import pygame
import threading

class SoundGenerator:
    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        # Initialize mixer with 16-bit integer samples, 2 channels
        try:
            pygame.mixer.init(frequency=sample_rate, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(32) # Allow multiple notes at once
        except pygame.error as e:
            print(f"Warning: Could not initialize pygame mixer: {e}")
            self.disabled = True
            return
            
        self.disabled = False
        self.sounds = {}
        
        # Fundamental frequency of A4
        self.A4 = 440.0
        
        # Note names for one octave
        # Note names for one octave (French)
        self.note_names = ['Do', 'Do#', 'Re', 'Re#', 'Mi', 'Fa', 'Fa#', 'Sol', 'Sol#', 'La', 'La#', 'Si']
        
        # Pre-generate sounds for a few octaves
        print("Generating synthesized sounds...")
        self._generate_octave(3)
        self._generate_octave(4)
        self._generate_octave(5)
        print("Sounds generated.")

    def _generate_sine_wave(self, freq, duration=0.5):
        """
        Generate a sine wave with a simple fade-out envelope.
        """
        if self.disabled:
             return None

        # Time axis
        t = np.linspace(0, duration, int(self.sample_rate * duration), False)
        
        # Generate sine wave
        wave = np.sin(2 * np.pi * freq * t)
        
        # Apply envelope (fade out linear)
        envelope = np.linspace(1.0, 0.0, len(t))
        wave = wave * envelope
        
        # Scale to 16-bit integer range
        wave = (wave * 32767).astype(np.int16)
        
        # Stereo (duplicate for left/right)
        stereo = np.column_stack((wave, wave))
        
        # Create Pygame sound object
        return pygame.sndarray.make_sound(stereo)

    def _generate_octave(self, octave):
        """
        Generate sounds for all notes in a given octave.
        """
        if self.disabled:
            return

        # Distance from A4 in semitones
        # A4 is in octave 4. Index of A is 9.
        # Formula: freq = A4 * 2^((n)/12)
        
        base_octave = 4
        a4_index = 9 # Index of 'La' in notes list (0=Do, ..., 9=La)
        
        for i, note in enumerate(self.note_names):
            note_name = f"{note}{octave}"
            
            # Semitone difference from A4
            # (octave - 4) * 12 + (note_index - 9)
            n_semitones = (octave - base_octave) * 12 + (i - a4_index)
            freq = self.A4 * (2 ** (n_semitones / 12.0))
            
            self.sounds[note_name] = self._generate_sine_wave(freq)

    def play(self, note_name):
        """
        Play a specific note (e.g., 'C4').
        """
        if self.disabled:
            print(f"[Sound Disabled] Playing {note_name}")
            return

        if note_name in self.sounds:
            self.sounds[note_name].play()
        else:
            print(f"Warning: Note {note_name} not found.")

    def quit(self):
        if not self.disabled:
            pygame.mixer.quit()
