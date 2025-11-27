#!/usr/bin/env python3
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib

# Use TkAgg so we can embed in Tkinter
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.io import wavfile

import tkinter as tk
from tkinter import ttk


def find_wav_files():
    root = Path.cwd()
    return [p for p in root.rglob("*.wav")]


def create_app(wav_files):
    if not wav_files:
        print("No .wav files found in current directory or subdirectories.")
        sys.exit(1)

    root = tk.Tk()
    root.title("WAV Viewer")

    # Handle X button close
    def on_close():
        root.quit()
        root.destroy()
        plt.close('all')
        sys.exit(0)

    root.protocol("WM_DELETE_WINDOW", on_close)

    # Root layout: two columns: left list, right plot
    root.columnconfigure(0, weight=0)  # list
    root.columnconfigure(1, weight=1)  # plot
    root.rowconfigure(0, weight=1)

    # ===== LEFT: list frame (uses pack internally) =====
    frame_left = ttk.Frame(root, padding=5)
    frame_left.grid(row=0, column=0, sticky="ns")

    label_list = ttk.Label(frame_left, text="WAV files:")
    label_list.pack(anchor="nw")

    listbox = tk.Listbox(frame_left, exportselection=False, height=15)
    scrollbar = ttk.Scrollbar(frame_left, orient="vertical", command=listbox.yview)
    listbox.config(yscrollcommand=scrollbar.set)

    for i, p in enumerate(wav_files):
        listbox.insert(tk.END, f"{i}: {p.name}")

    listbox.pack(side="left", fill="y")
    scrollbar.pack(side="right", fill="y")

    # ===== RIGHT: plot frame (pack inside this frame only) =====
    frame_right = ttk.Frame(root, padding=5)
    frame_right.grid(row=0, column=1, sticky="nsew")

    # Matplotlib figure
    fig, ax = plt.subplots(figsize=(8, 4))
    # Leave space at bottom for slider
    plt.subplots_adjust(bottom=0.25, left=0.1, right=0.95)

    # Empty line; we reuse this for waveform, other modes will clear ax
    (line,) = ax.plot([], [], linewidth=0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")

    # Zoom slider (time window, used only in waveform mode)
    axcolor = "lightgoldenrodyellow"
    ax_window = fig.add_axes([0.15, 0.05, 0.7, 0.03], facecolor=axcolor)
    window_slider = Slider(
        ax=ax_window,
        label="Window (s)",
        valmin=0.001,
        valmax=1.0,
        valinit=1.0,
    )

    # Embed figure in Tk
    canvas = FigureCanvasTkAgg(fig, master=frame_right)
    canvas_widget = canvas.get_tk_widget()

    # Toolbar
    toolbar = NavigationToolbar2Tk(canvas, frame_right)
    toolbar.update()

    # Plot mode selector (waveform / FFT / spectrogram)
    mode_frame = ttk.LabelFrame(frame_right, text="Plot mode", padding=2)
    mode_var = tk.StringVar(value="waveform")  # default mode

    # We'll define callback later, after state/redraw funcs exist
    # For now just create the buttons:
    radio_waveform = ttk.Radiobutton(
        mode_frame, text="Waveform", value="waveform", variable=mode_var
    )
    radio_fft = ttk.Radiobutton(
        mode_frame, text="FFT", value="fft", variable=mode_var
    )
    radio_spec = ttk.Radiobutton(
        mode_frame, text="Spectrogram", value="spectrogram", variable=mode_var
    )

    radio_waveform.pack(side="left", padx=5)
    radio_fft.pack(side="left", padx=5)
    radio_spec.pack(side="left", padx=5)

    # Pack order inside frame_right:
    mode_frame.pack(side=tk.TOP, fill=tk.X)
    canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    toolbar.pack(side=tk.BOTTOM, fill=tk.X)

    # ---- Shared state ----
    state = {
        "sample_rate": None,
        "data": None,
        "time": None,
        "duration": 0.0,
        "current_index": None,
        "mode": "waveform",
        "line": line,
    }

    # ===== Redraw functions for each mode =====

    def redraw_waveform():
        """Draw time-domain waveform with zoom slider support."""
        data = state["data"]
        time_arr = state["time"]
        duration = state["duration"]
        if data is None or time_arr is None:
            return

        ax.clear()
        line_obj, = ax.plot(time_arr, data, linewidth=0.5)
        state["line"] = line_obj

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title(f"Waveform: {os.path.basename(str(wav_files[state['current_index']]))}")

        # Y limits
        ymin, ymax = data.min(), data.max()
        if ymin == ymax:
            ymin -= 1
            ymax += 1
        ax.set_ylim(ymin * 1.1, ymax * 1.1)

        # X limits based on slider (center = middle of signal initially)
        if duration > 0:
            window = min(window_slider.val, duration)
            center = duration / 2.0
            left = center - window / 2.0
            right = center + window / 2.0
            if left < 0:
                left = 0
                right = window
            if right > duration:
                right = duration
                left = duration - window
            ax.set_xlim(left, right)
        else:
            ax.set_xlim(0, 1)

        canvas.draw_idle()

    def redraw_fft():
        """Draw magnitude spectrum (FFT) of entire signal."""
        data = state["data"]
        fs = state["sample_rate"]
        if data is None or fs is None or fs <= 0:
            return

        ax.clear()

        n = len(data)
        # Real FFT
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        spectrum = np.fft.rfft(data)
        mag = np.abs(spectrum)
        # Convert to dB, avoid log(0)
        mag_db = 20 * np.log10(mag + 1e-12)

        ax.plot(freqs, mag_db, linewidth=0.5)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_title(f"FFT: {os.path.basename(str(wav_files[state['current_index']]))}")
        ax.set_xlim(0, fs / 2)

        # Optional: auto y-limits
        ymin, ymax = mag_db.min(), mag_db.max()
        if ymin == ymax:
            ymin -= 1
            ymax += 1
        ax.set_ylim(ymin - 3, ymax + 3)

        state["line"] = None
        canvas.draw_idle()

    def redraw_spectrogram():
        """Draw spectrogram of entire signal."""
        data = state["data"]
        fs = state["sample_rate"]
        if data is None or fs is None or fs <= 0:
            return

        ax.clear()
        # NFFT and noverlap can be tweaked
        ax.specgram(data, NFFT=1024, Fs=fs, noverlap=512)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"Spectrogram: {os.path.basename(str(wav_files[state['current_index']]))}")

        state["line"] = None
        canvas.draw_idle()

    def redraw_current_mode():
        """Redraw using whichever mode is active."""
        mode = state["mode"]
        if mode == "waveform":
            redraw_waveform()
        elif mode == "fft":
            redraw_fft()
        elif mode == "spectrogram":
            redraw_spectrogram()

    # ===== Logic: load wav + update state + redraw =====
    def load_file(idx: int):
        if idx < 0 or idx >= len(wav_files):
            return

        wav_path = wav_files[idx]
        sample_rate, data = wavfile.read(str(wav_path))

        if data.ndim == 2:
            data = data.mean(axis=1)

        n_samples = len(data)
        duration = n_samples / sample_rate if sample_rate > 0 else 0.0
        time_arr = np.arange(n_samples) / sample_rate if sample_rate > 0 else np.arange(n_samples)

        state["sample_rate"] = sample_rate
        state["data"] = data
        state["time"] = time_arr
        state["duration"] = duration
        state["current_index"] = idx

        print(f"Loaded: {wav_path}")
        print(f"Sample rate: {sample_rate} Hz")
        print(f"Duration: {duration:.3f} s")
        print(f"Samples: {n_samples}")

        # Reset slider to a good default for this file
        if duration > 0:
            window_slider.set_val(min(1.0, duration))
        else:
            window_slider.set_val(1.0)

        redraw_current_mode()

    # ===== Zoom update (slider) =====
    def update_zoom(_):
        # Only affects waveform mode
        if state["mode"] != "waveform":
            return

        duration = state["duration"]
        data = state["data"]
        if duration <= 0 or data is None:
            return

        # Find current center from x-limits so that panning is preserved
        x_min, x_max = ax.get_xlim()
        center = (x_min + x_max) / 2.0

        window = window_slider.val
        if window > duration:
            window = duration

        left = center - window / 2.0
        right = center + window / 2.0

        if left < 0:
            left = 0
            right = window
        if right > duration:
            right = duration
            left = duration - window

        ax.set_xlim(left, right)
        canvas.draw_idle()

    window_slider.on_changed(update_zoom)

    # ===== Mode radio buttons callback =====
    def on_mode_change():
        state["mode"] = mode_var.get()
        redraw_current_mode()

    # Connect radio buttons to callback
    radio_waveform.config(command=on_mode_change)
    radio_fft.config(command=on_mode_change)
    radio_spec.config(command=on_mode_change)

    # ===== Listbox selection handler =====
    def on_list_select(event):
        selection = listbox.curselection()
        if not selection:
            return
        idx = selection[0]
        load_file(idx)

    listbox.bind("<<ListboxSelect>>", on_list_select)

    # Load first file by default
    listbox.selection_set(0)
    listbox.event_generate("<<ListboxSelect>>")

    return root


if __name__ == "__main__":
    wav_files = find_wav_files()
    app = create_app(wav_files)
    app.mainloop()