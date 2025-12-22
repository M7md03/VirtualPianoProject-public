import numpy as np
import os

class KeyMapper:
    def __init__(self, keys_dir="keys", octave=4):
        self.octave = octave
        self.white_keys_path = os.path.join(keys_dir, "key_regions.npy")
        self.black_keys_path = os.path.join(keys_dir, "black_key_regions.npy")
        
        self.white_keys = []
        self.black_keys = []
        
        if os.path.exists(self.white_keys_path):
            self.white_keys = np.load(self.white_keys_path)
        else:
            print(f"Warning: {self.white_keys_path} not found. Run calibrate.py first.")

        if os.path.exists(self.black_keys_path):
            self.black_keys = np.load(self.black_keys_path)
        else:
             print(f"Warning: {self.black_keys_path} not found (might be normal if no black keys detected).")

        self.white_note_names = ['Do', 'Re', 'Mi', 'Fa', 'Sol', 'La', 'Si', 'Do']
        self.black_note_names = ['Do#', 'Re#', 'Fa#', 'Sol#', 'La#']

    def get_note_at(self, x, y):
        """
        Check if point (x,y) hits a key.
        Priority: Black keys > White keys.
        """
        for i, rect in enumerate(self.black_keys):
            bx, by, bw, bh = rect
            extended_bh = bh * 3.5
            if bx <= x <= bx + bw and by <= y <= by + extended_bh:
                if i < len(self.black_note_names):
                    note = self.black_note_names[i]
                    return f"{note}{self.octave}"
                else:
                    return f"Unknown-Black-{i}"

        for i, rect in enumerate(self.white_keys):
            wx, wy, ww, wh = rect
            if wx <= x <= wx + ww and wy <= y <= wy + wh:
                if i < len(self.white_note_names):
                    note = self.white_note_names[i]
                    current_octave = self.octave
                    if i == 7: 
                        current_octave += 1
                        note = 'Do' 
                    return f"{note}{current_octave}"
                else:
                    return f"Unknown-White-{i}"
        
        return None

    def get_key_rects(self):
        """
        Return lists of (rect, note_name, is_black) for visualization.
        """
        rects = []
        
        for i, rect in enumerate(self.white_keys):
            if i < len(self.white_note_names):
                note = self.white_note_names[i]
                current_octave = self.octave
                if i == 7: current_octave += 1
                full_note = f"{note}{current_octave}"
                rects.append((rect, full_note, False))
                
        for i, rect in enumerate(self.black_keys):
             if i < len(self.black_note_names):
                full_note = f"{self.black_note_names[i]}{self.octave}"
                rects.append((rect, full_note, True))
                
        return rects
