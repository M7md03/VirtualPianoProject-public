import numpy as np
import pygame
import threading

class SoundGenerator:
    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        try:
            pygame.mixer.init(frequency=sample_rate, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(32)
        except pygame.error as e:
            print(f"Warning: Could not initialize pygame mixer: {e}")
            self.disabled = True
            return
            
        self.disabled = False
        self.sounds = {}
        
        self.A4 = 440.0
        
        self.note_names = ['Do', 'Do#', 'Re', 'Re#', 'Mi', 'Fa', 'Fa#', 'Sol', 'Sol#', 'La', 'La#', 'Si']
        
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

        t = np.linspace(0, duration, int(self.sample_rate * duration), False)
        
        wave = np.sin(2 * np.pi * freq * t)
        
        envelope = np.linspace(1.0, 0.0, len(t))
        wave = wave * envelope
        
        wave = (wave * 32767).astype(np.int16)
        
        stereo = np.column_stack((wave, wave))
        
        return pygame.sndarray.make_sound(stereo)

    def _generate_octave(self, octave):
        """
        Generate sounds for all notes in a given octave.
        """
        if self.disabled:
            return

        base_octave = 4
        a4_index = 9 
        
        for i, note in enumerate(self.note_names):
            note_name = f"{note}{octave}"
            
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
