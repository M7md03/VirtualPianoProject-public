import numpy as np
import os
import json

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


        self.key_map_path = os.path.join(os.path.dirname(__file__), "..", "assets", "key_map.json")
        self.use_custom_map = False
        
        if os.path.exists(self.key_map_path):
            try:
                with open(self.key_map_path, 'r') as f:
                    data = json.load(f)
                    
                self.white_defs = data.get("white_keys", [])
                self.black_defs = data.get("black_keys", [])
                
                # REVERSE to support Right-to-Left (High -> Low mapping)
                # User request: "Reverse every note"
                self.white_defs.reverse()
                self.black_defs.reverse()
                
                self.use_custom_map = True
                print(f"[INFO] Loaded and reversed key map from {self.key_map_path}")
            except Exception as e:
                 print(f"[ERROR] Failed to load key_map.json: {e}")

        # Fallback defaults
        self.white_note_names = ['Do', 'Re', 'Mi', 'Fa', 'Sol', 'La', 'Si', 'Do']
        self.black_note_names = ['Do#', 'Re#', 'Fa#', 'Sol#', 'La#']

        return None

    def get_key_data(self, x, y):
        """
        Check if point (x,y) hits a key and return full data.
        Returns dict with keys: 'note_name', 'sound_file' (optional), 'index', 'type'
        """
        # --- BLACK KEYS ---
        for i, rect in enumerate(self.black_keys):
            bx, by, bw, bh = rect
            extended_bh = bh * 3.5
            if bx <= x <= bx + bw and by <= y <= by + extended_bh:
                data = {'index': i, 'type': 'black'}
                
                if self.use_custom_map and len(self.black_defs) > 0:
                    # Use definition directly if within range
                    if i < len(self.black_defs):
                        key_def = self.black_defs[i]
                        data['note_name'] = self._format_note_from_def(key_def)
                        data['sound_file'] = key_def.get('sound')
                    else:
                        # Cyclic Extrapolation (High -> Low)
                        cycle_len = len(self.black_defs)
                        cycle_idx = i % cycle_len
                        octave_drop = i // cycle_len
                        
                        base_def = self.black_defs[cycle_idx]
                        
                        base_formatted = self._format_note_from_def(base_def)
                        base_note_core = ''.join(c for c in base_formatted if not c.isdigit())
                        base_octave = int(''.join(c for c in base_formatted if c.isdigit()) or 4)
                        
                        current_octave = base_octave - octave_drop
                        note_name = f"{base_note_core}{current_octave}"
                        
                        data['note_name'] = note_name
                        data['sound_file'] = f"{note_name}.wav"
                    
                elif i < len(self.black_note_names):
                    note = self.black_note_names[i]
                    data['note_name'] = f"{note}{self.octave}"
                else:
                    data['note_name'] = f"Unknown-Black-{i}"
                return data

        # --- WHITE KEYS ---
        for i, rect in enumerate(self.white_keys):
            wx, wy, ww, wh = rect
            if wx <= x <= wx + ww and wy <= y <= wy + wh:
                data = {'index': i, 'type': 'white'}
                
                if self.use_custom_map and len(self.white_defs) > 0:
                    # Use definition directly if within range
                    if i < len(self.white_defs):
                        key_def = self.white_defs[i]
                        data['note_name'] = self._format_note_from_def(key_def)
                        data['sound_file'] = key_def.get('sound')
                    else:
                        # Cyclic Extrapolation (High -> Low)
                        cycle_len = 7
                        cycle_idx = i % cycle_len
                        octave_drop = i // cycle_len
                        
                        # Use the first 7 keys as the cycle template
                        if cycle_idx < len(self.white_defs):
                            base_def = self.white_defs[cycle_idx]
                            
                            base_formatted = self._format_note_from_def(base_def)
                            base_note_core = ''.join(c for c in base_formatted if not c.isdigit())
                            base_octave = int(''.join(c for c in base_formatted if c.isdigit()) or 4)
                            
                            current_octave = base_octave - octave_drop
                            note_name = f"{base_note_core}{current_octave}"
                            
                            data['note_name'] = note_name
                            data['sound_file'] = f"{note_name}.wav"
                        else:
                             data['note_name'] = f"Unknown-White-{i}"

                elif i < len(self.white_note_names):
                    note = self.white_note_names[i]
                    current_octave = self.octave
                    if i == 7: 
                        current_octave += 1
                        note = 'Do' 
                    data['note_name'] = f"{note}{current_octave}"
                else:
                    data['note_name'] = f"Unknown-White-{i}"
                return data
        
        return None

    def get_note_at(self, x, y):
        """
        Check if point (x,y) hits a key.
        Priority: Black keys > White keys.
        """
        data = self.get_key_data(x, y)
        if data:
            return data['note_name']
        return None

    def _format_note_from_def(self, key_def):
        """Helper to convert JSON definition to SoundGenerator note string."""
        # JSON has "note": "Do" or "Do'". 
        # Also "name": "C4".
        # SoundGenerator expects "Do4", "Do#4".
        
        note = key_def.get("note", "Do")
        name = key_def.get("name", "C4")
        
        # Infer octave from name (C4 -> 4)
        octave = 4
        if name and name[-1].isdigit():
            octave = int(name[-1])
            
        # Clean up note name for internal synth (remove ' for Do')
        clean_note = note.replace("'", "")
        
        return f"{clean_note}{octave}"

    def get_key_rects(self):
        """
        Return lists of (rect, note_name, is_black) for visualization.
        """
        rects = []
        
        for i, rect in enumerate(self.white_keys):
            if self.use_custom_map and len(self.white_defs) > 0:
                 if i < len(self.white_defs):
                     full_note = self._format_note_from_def(self.white_defs[i])
                 else:
                     cycle_len = 7
                     cycle_idx = i % cycle_len
                     octave_drop = i // cycle_len
                     
                     if cycle_idx < len(self.white_defs):
                         base_def = self.white_defs[cycle_idx]
                         base_formatted = self._format_note_from_def(base_def)
                         
                         base_note_core = ''.join(c for c in base_formatted if not c.isdigit())
                         base_octave = int(''.join(c for c in base_formatted if c.isdigit()) or 4)
                         
                         current_octave = base_octave - octave_drop
                         full_note = f"{base_note_core}{current_octave}"
                     else:
                         full_note = "?"
                     
                 rects.append((rect, full_note, False))
                 
            elif i < len(self.white_note_names):
                note = self.white_note_names[i]
                current_octave = self.octave
                if i == 7: current_octave += 1
                full_note = f"{note}{current_octave}"
                rects.append((rect, full_note, False))
                
        for i, rect in enumerate(self.black_keys):
             if self.use_custom_map and len(self.black_defs) > 0:
                 if i < len(self.black_defs):
                     full_note = self._format_note_from_def(self.black_defs[i])
                 else:
                     cycle_len = len(self.black_defs)
                     cycle_idx = i % cycle_len
                     octave_drop = i // cycle_len
                     
                     base_def = self.black_defs[cycle_idx]
                     base_formatted = self._format_note_from_def(base_def)
                     base_note_core = ''.join(c for c in base_formatted if not c.isdigit())
                     base_octave = int(''.join(c for c in base_formatted if c.isdigit()) or 4)
                     
                     current_octave = base_octave - octave_drop
                     full_note = f"{base_note_core}{current_octave}"
                 
                 rects.append((rect, full_note, True))
                 
             elif i < len(self.black_note_names):
                full_note = f"{self.black_note_names[i]}{self.octave}"
                rects.append((rect, full_note, True))
                
        return rects
