import tkinter as tk
from tkinter import messagebox, font as tkfont

import os
import sys
import threading
import time
sys.path.append(os.path.join(os.path.dirname(__file__), 'assets'))
try:
    from assets.piano_ascii import PIANO_ART
except ImportError:
    PIANO_ART = ""


class VirtualPianoGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Virtual Piano Project")
        self.state('zoomed')  # Maximize window to fill the screen
        self.configure(bg="#f5ecd7")
        self.resizable(False, False)
        
        # Colors
        self.color_paper = "#f5ecd7"
        self.color_wood = "#7f5539"
        self.color_btn = "#b08968"
        self.color_hover = "#ddb892"
        self.color_text = "#fffbe7"

        self.custom_font = tkfont.Font(family="Georgia", size=12)
        self.header_font = tkfont.Font(family="Georgia", size=36, weight="bold")
        
        self.create_widgets()
        
        # Start the "Intro" animation
        self.animate_ascii_typing(PIANO_ART)

    def create_widgets(self):
        # Header with a subtle fade-in effect would go here
        self.header = tk.Label(self, text="Virtual Piano", font=self.header_font, bg=self.color_paper, fg=self.color_wood)
        self.header.pack(pady=(30, 10))

        # Piano ASCII Art (Target for typing animation)
        self.piano_label = tk.Label(self, text="", font=("Courier New", 8), bg=self.color_paper, fg=self.color_wood, justify="left")
        self.piano_label.pack(pady=10)

        # Button Frame
        self.btn_frame = tk.Frame(self, bg=self.color_paper)
        self.btn_frame.pack(pady=20)

        # Create Buttons with hover animations
        self.start_camera_btn = self.create_animated_button("Start Camera", self.start_camera, 0, 0)
        self.calibrate_btn = self.create_animated_button("Calibrate", self.calibrate, 0, 1)
        self.test_images_btn = self.create_animated_button("Test Images", self.test_on_images, 1, 0)
        self.exit_btn = self.create_animated_button("Exit", self.quit, 1, 1)

        # Status Bar
        self.status_label = tk.Label(self, text=" System Ready", anchor="w", bg=self.color_wood, fg=self.color_text, font=("Georgia", 10))
        self.status_label.pack(side="bottom", fill="x")

    # --- ANIMATION LOGIC ---

    def animate_ascii_typing(self, text, index=0):
        """Animates text appearing character by character (faster)."""
        step = 15  # Show 15 chars per frame
        delay = 7  # 1 ms delay between frames
        if index <= len(text):
            current_text = text[:index]
            self.piano_label.config(text=current_text)
            self.after(delay, self.animate_ascii_typing, text, index + step)

    def create_animated_button(self, text, command, row, col):
        """Creates a button that reacts to hover with color transitions."""
        container = tk.Canvas(self.btn_frame, width=180, height=50, bg=self.color_paper, highlightthickness=0)
        container.grid(row=row, column=col, padx=15, pady=15)

        # Draw the base "pill" shape
        rect = container.create_rounded_rect(0, 0, 180, 50, radius=20, fill=self.color_btn, outline="")
        btn_text = container.create_text(90, 25, text=text, fill=self.color_text, font=self.custom_font)

        # Bind animations
        def on_enter(e):
            container.itemconfig(rect, fill=self.color_hover)
            self.status_label.config(text=f" Select: {text}")
            
        def on_leave(e):
            container.itemconfig(rect, fill=self.color_btn)
            self.status_label.config(text=" System Ready")

        def on_click(e):
            command()

        container.bind("<Enter>", on_enter)
        container.bind("<Leave>", on_leave)
        container.bind("<Button-1>", on_click)
        return container

    def pulse_status(self, color_state=0):
        """Makes the status bar pulse when a script is running."""
        if "Ready" not in self.status_label.cget("text"):
            colors = ["#7f5539", "#8e6345", "#a07456", "#8e6345"]
            next_state = (color_state + 1) % len(colors)
            self.status_label.config(bg=colors[next_state])
            self.after(200, self.pulse_status, next_state)
        else:
            self.status_label.config(bg=self.color_wood)

    # --- SCRIPT EXECUTION (With Threading) ---

    def run_script_threaded(self, script_name, label_text):
        def task():
            self.status_label.config(text=f" Running: {label_text}...")
            self.pulse_status() # Start the pulse animation
            try:
                import subprocess
                completed = subprocess.run([sys.executable, script_name], capture_output=True, text=True)
                # Show results in main thread
                self.after(0, lambda: messagebox.showinfo("Output", completed.stdout or "Finished"))
            except Exception as e:
                self.after(0, lambda: messagebox.showinfo("Error", str(e)))
            
            self.status_label.config(text=" System Ready")

        threading.Thread(target=task, daemon=True).start()

    def start_camera(self): self.run_script_threaded('android_camera.py', "Camera")
    def calibrate(self): self.run_script_threaded('calibrate.py', "Calibration")
    def test_on_images(self): self.run_script_threaded('main.py', "Testing")

# Helper to draw rounded rectangles on Canvas
def _create_rounded_rect(self, x1, y1, x2, y2, radius=25, **kwargs):
    points = [x1+radius, y1, x1+radius, y1, x2-radius, y1, x2-radius, y1, x2, y1, x2, y1+radius, x2, y1+radius, x2, y2-radius, x2, y2-radius, x2, y2, x2-radius, y2, x2-radius, y2, x1+radius, y2, x1+radius, y2, x1, y2, x1, y2-radius, x1, y2-radius, x1, y1+radius, x1, y1+radius, x1, y1]
    return self.create_polygon(points, **kwargs, smooth=True)

tk.Canvas.create_rounded_rect = _create_rounded_rect

if __name__ == "__main__":
    app = VirtualPianoGUI()
    app.mainloop()