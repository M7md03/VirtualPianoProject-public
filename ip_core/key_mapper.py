import numpy as np
import os

class KeyMapper:
    def __init__(self, keys_dir="keys", octave=4):
        self.octave = octave
        self.white_keys_path = os.path.join(keys_dir, "key_regions.npy")
        self.black_keys_path = os.path.join(keys_dir, "black_key_regions.npy")
        
        self.white_keys = []
        self.black_keys = []
        
        # Load keys if they exist
        if os.path.exists(self.white_keys_path):
            self.white_keys = np.load(self.white_keys_path)
        else:
            print(f"Warning: {self.white_keys_path} not found. Run calibrate.py first.")

        if os.path.exists(self.black_keys_path):
            self.black_keys = np.load(self.black_keys_path)
        else:
             print(f"Warning: {self.black_keys_path} not found (might be normal if no black keys detected).")

        # Note definitions for one octave (C Major scale in French)
        self.white_note_names = ['Do', 'Re', 'Mi', 'Fa', 'Sol', 'La', 'Si', 'Do']
        # Black keys mapping: Index -> Note Name
        # 0: Do#, 1: Re#, 2: Fa#, 3: Sol#, 4: La#
        self.black_note_names = ['Do#', 'Re#', 'Fa#', 'Sol#', 'La#']

    def get_note_at(self, x, y):
        """
        Check if point (x,y) hits a key.
        Priority: Black keys > White keys.
        """
        # Check black keys first (they are on top)
        for i, rect in enumerate(self.black_keys):
            bx, by, bw, bh = rect
            # Vertical extension: Allow 250% tolerance (3.5x) below the visual black key
            # This covers cases where the finger covers the key but the detected "tip" 
            # is the shadow or knuckle further down.
            extended_bh = bh * 3.5
            if bx <= x <= bx + bw and by <= y <= by + extended_bh:
                if i < len(self.black_note_names):
                    note = self.black_note_names[i]
                    # Adjust octave if needed (e.g. if we have multiple octaves, logic would be more complex)
                    # For the last C (index 7 of white keys), it belongs to next octave
                    # But black keys are usually within the octave
                    return f"{note}{self.octave}"
                else:
                    return f"Unknown-Black-{i}"

        # Check white keys
        for i, rect in enumerate(self.white_keys):
            wx, wy, ww, wh = rect
            if wx <= x <= wx + ww and wy <= y <= wy + wh:
                if i < len(self.white_note_names):
                    note = self.white_note_names[i]
                    current_octave = self.octave
                    # The last 'C' starts the next octave
                    if i == 7: 
                        current_octave += 1
                        note = 'Do' # Reset to Do
                    return f"{note}{current_octave}"
                else:
                    return f"Unknown-White-{i}"
        
        return None

    def get_key_rects(self):
        """
        Return lists of (rect, note_name, is_black) for visualization.
        """
        rects = []
        
        # White keys
        for i, rect in enumerate(self.white_keys):
            if i < len(self.white_note_names):
                note = self.white_note_names[i]
                current_octave = self.octave
                if i == 7: current_octave += 1
                full_note = f"{note}{current_octave}"
                rects.append((rect, full_note, False))
                
        # Black keys
        for i, rect in enumerate(self.black_keys):
             if i < len(self.black_note_names):
                full_note = f"{self.black_note_names[i]}{self.octave}"
                rects.append((rect, full_note, True))
                
        return rects
