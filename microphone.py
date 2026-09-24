import os
import sounddevice as sd
import numpy as np
import matplotlib.pyplot as plt

SAMPLE_RATE = 44100
CHUNK_SIZE = 4096

# Complete recording
recording = []

# Current audio chunk
live_audio = np.zeros(CHUNK_SIZE)

# Recording status
recording_active = True


def audio_callback(indata, frames, time, status):
    global live_audio

    if status:
        print(status)

    # Store only the current chunk for the live graph
    live_audio = indata[:, 0].copy()

    # Store a copy for the final recording
    recording.append(live_audio.copy())


def stop_recording(event):
    global recording_active

    # Enter key
    if event.key == "enter":
        recording_active = False
        print("Stopping recording...")


# -----------------------------------
# CREATE GRAPH
# -----------------------------------
 
 
plt.ion()

fig, ax = plt.subplots(figsize=(12, 5))

time_axis = np.arange(CHUNK_SIZE) / SAMPLE_RATE

line, = ax.plot(time_axis, live_audio)

ax.set_xlim(0, CHUNK_SIZE / SAMPLE_RATE)
ax.set_ylim(-1, 1)

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude")
ax.set_title("LIVE RECORDING — Press ENTER to stop")

# Listen for keyboard input from graph
fig.canvas.mpl_connect("key_press_event", stop_recording)


# -----------------------------------
# START MICROPHONE
# -----------------------------------

stream = sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    blocksize=CHUNK_SIZE,
    dtype="float32",
    callback=audio_callback
)

stream.start()

print("Recording started...")
print("Click the graph window, then press ENTER to stop.")


# -----------------------------------
# LIVE GRAPH
# -----------------------------------

while recording_active:

    # Show ONLY the current chunk
    line.set_ydata(live_audio)

    fig.canvas.draw_idle()
    fig.canvas.flush_events()

    plt.pause(0.01)


# -----------------------------------
# STOP MICROPHONE
# -----------------------------------

stream.stop()
stream.close()

print("Recording stopped.")


# -----------------------------------
# COMBINE ALL CHUNKS
# -----------------------------------

audio = np.concatenate(recording)

duration = len(audio) / SAMPLE_RATE

print("Total samples:", len(audio))
print("Duration:", duration, "seconds")

file_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "recording.npy"
)

np.save(file_path, audio)

print("Recording saved to:", file_path)
# -----------------------------------
# SHOW COMPLETE RECORDING


# -----------------------------------

ax.clear()

final_time = np.arange(len(audio)) / SAMPLE_RATE

ax.plot(final_time, audio)

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude")
ax.set_title("COMPLETE RECORDING")

ax.set_xlim(0, duration)

ax.grid(True)

fig.canvas.draw()

plt.ioff()

print("Complete recording displayed.")

plt.show()