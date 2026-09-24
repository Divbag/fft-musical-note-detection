# FFT-Based Musical Note Detection

A Python project that records audio through a microphone and detects the dominant musical note using a custom Fast Fourier Transform (FFT), cubic spline interpolation, numerical differentiation, bisection, and harmonic analysis.

## Project Overview

This project analyzes a recorded audio segment and estimates the musical note being played.

The typical recording contains **one musical note played multiple times**. The system analyzes the selected audio segment and identifies the dominant frequency associated with that note.

If the recording contains multiple notes, the current implementation is designed to detect only the **highest-frequency note within the 0th/first octave range considered by the program**. It is not a polyphonic note-separation system and does not independently classify every note present in a recording.

## Main Features

- Records audio from a microphone.
- Saves the recorded signal as a NumPy `.npy` file.
- Extracts a selected time segment from the recording.
- Applies zero-padding to obtain a power-of-two FFT size.
- Uses a custom recursive FFT implementation.
- Computes the positive-frequency magnitude spectrum.
- Uses natural cubic spline interpolation to smooth the spectrum.
- Calculates the spline derivative.
- Uses bisection to locate candidate stationary points.
- Finds the dominant spectral peak.
- Searches for harmonic peaks near multiples of the dominant frequency.
- Maps the detected frequency to the closest musical note using the equal-tempered scale.
- Calculates:
  - Frequency error
  - Percentage error
  - Difference in cents
  - Match classification

## Project Structure

```text
fft-musical-note-detection/
│
├── README.md
├── .gitignore
├── fft_Note-match_classification.py
└── microphone_recording.py
```

### File Descriptions

| File | Description |
|---|---|
| `microphone_recording.py` | Records audio through the microphone, displays the signal, and saves it as `recording.npy`. |
| `fft_Note-match_classification.py` | Processes the recording, detects the dominant frequency, identifies the closest musical note, and reports the detection accuracy. |
| `recording.npy` | Generated audio data used by the FFT analysis. This file is generated locally and should generally not be committed to GitHub. |

## Processing Pipeline

```text
Microphone Recording
        |
        v
Save Audio as recording.npy
        |
        v
Load Audio Recording
        |
        v
Select Time Segment
        |
        v
Zero-Padding to Power-of-Two Length
        |
        v
Custom Recursive FFT
        |
        v
Magnitude Spectrum
        |
        v
Natural Cubic Spline Interpolation
        |
        v
Spline Derivative
        |
        v
Bisection-Based Peak Detection
        |
        v
Dominant Frequency Identification
        |
        v
Harmonic Frequency Analysis
        |
        v
Closest Musical Note Detection
        |
        v
Frequency Error and Cents Classification
```

## Technical Details

### 1. Audio Sampling

The project uses the following recording parameters:

- **Sampling rate:** `44100 Hz`
- **Microphone chunk size:** `4096`
- **Analysis start time:** `7.4 seconds`
- **Analysis end time:** `12.0 seconds`

The analysis script loads the recording from:

```text
recording.npy
```

The selected time interval is extracted before the FFT calculation.

### 2. Custom FFT Implementation

The project includes a custom recursive function:

```python
FastFT(f, N)
```

The function uses recursive decomposition and complex twiddle factors to calculate the Fourier transform of the signal.

The signal is zero-padded to the next power of two because the recursive FFT implementation expects a suitable transform length.

### 3. Cubic Spline Interpolation

After calculating the FFT magnitude spectrum, the project constructs a natural cubic spline.

The spline implementation includes:

- Calculation of interval widths
- Slope estimation
- A tridiagonal system
- Forward elimination
- Back substitution
- Cubic spline coefficients
- Spline evaluation
- Spline derivative evaluation

The spline is used to obtain a smoother representation of the magnitude spectrum and support numerical peak detection.

### 4. Peak Detection

The derivative of the cubic spline is evaluated over candidate intervals.

The program searches for locations where the derivative changes from positive to negative. These locations are treated as candidate local maxima.

A bisection procedure is then used to refine the location of the stationary point.

The global maximum among the detected stationary points is selected as the dominant frequency.

### 5. Harmonic Analysis

The program searches for possible harmonic peaks near:

```text
2 × dominant frequency
3 × dominant frequency
4 × dominant frequency
```

A tolerance of approximately ±1% is used when searching for harmonic peaks.

This provides additional information about the frequency structure of the recorded sound.

## Musical Note Identification

The closest musical note is calculated using the standard reference:

```text
A4 = 440 Hz
```

The program evaluates MIDI note values in the range:

```text
21–108
```

For a detected frequency, the system finds the closest reference note and calculates the difference between the detected and reference frequencies.

The output includes:

- Detected frequency
- Closest musical note
- Reference frequency
- Absolute frequency error
- Percentage error
- Difference in cents

## Match Classification

The detected note is classified using the following cent-error thresholds:

| Cents Difference | Classification |
|---:|---|
| `≤ 10 cents` | Very close match |
| `≤ 25 cents` | Close match |
| `≤ 50 cents` | Moderate deviation |
| `> 50 cents` | Large deviation |

These classifications describe the difference between the detected frequency and the closest equal-tempered reference note. They do not guarantee that the recording contains only one frequency component.

## Recording Assumption and Detection Scope

The primary use case is:

> A single musical note is played multiple times during the recording.

The program analyzes the selected segment as a combined signal rather than separately segmenting every individual note occurrence.

### If Multiple Notes Are Present

When multiple notes occur in the recording:

- The program does not perform full polyphonic transcription.
- It does not independently identify every note.
- The result is based on the frequency peak selected by the current detection procedure.
- Under the intended project behavior, the highest-frequency note within the relevant 0th/first-octave detection range is the note that is reported.

Therefore, the current system should be described as a **dominant-frequency musical note detector**, not a complete multi-note recognition system.

## Installation

### Requirements

- Python 3.x
- NumPy
- Matplotlib
- SoundDevice

Install the required libraries with:

```bash
pip install numpy matplotlib sounddevice
```

Depending on the operating system, `sounddevice` may also require an installed PortAudio backend.

## How to Run

### Step 1: Record Audio

Run the microphone recording script:

```bash
python microphone_recording.py
```

The script:

1. Starts microphone recording.
2. Displays the live signal.
3. Stops recording when the user presses Enter, according to the script's input handling.
4. Saves the complete recording as:

```text
recording.npy
```

### Step 2: Detect the Musical Note

Run the analysis script:

```bash
python fft_Note-match_classification.py
```

The script loads `recording.npy`, analyzes the selected time interval, plots the relevant spectrum and spline, and prints the detected note and error metrics.

## Example Output Information

The exact output depends on the recording. The program is designed to report information similar to:

```text
Detected frequency
Closest musical note
Reference frequency
Frequency error
Percentage error
Cents difference
Match classification
```

## Important Limitations

- The analysis depends on the quality of the microphone recording.
- Background noise can create additional spectral peaks.
- The selected analysis interval is fixed in the current implementation.
- The system does not fully separate individual note repetitions.
- The system is not designed for complete polyphonic transcription.
- Multiple notes may affect the detected dominant frequency.
- Harmonic components may be stronger than the fundamental frequency in some recordings.
- The result depends on the custom FFT, spline interpolation, peak-selection logic, and selected frequency range.
- `recording.npy` can be large and should generally be excluded from version control.

## Recommended `.gitignore`

Add the following entries to `.gitignore`:

```gitignore
__pycache__/
*.py[cod]
recording.npy
.venv/
venv/
.env
.DS_Store
```

## Technologies Used

- Python
- NumPy
- Matplotlib
- SoundDevice
- Fast Fourier Transform
- Natural cubic spline interpolation
- Numerical differentiation
- Bisection method
- Musical note and frequency analysis

## Future Improvements

Possible future improvements include:

- Automatically detecting the active portion of the recording.
- Splitting the recording into individual note repetitions.
- Supporting configurable start and end times.
- Applying window functions before the FFT.
- Improving fundamental-frequency detection when harmonics are stronger.
- Adding noise filtering and preprocessing.
- Supporting detection of multiple notes separately.
- Adding a graphical user interface.
- Exporting detection results to CSV or JSON.
- Comparing the custom FFT with NumPy's FFT implementation.
- Adding automated tests for the spline, derivative, bisection, and note-matching functions.

## Academic / Numerical Methods Covered

This project combines signal processing and numerical methods, including:

- Discrete Fourier analysis
- Recursive FFT computation
- Complex numbers
- Zero-padding
- Cubic spline interpolation
- Tridiagonal systems
- Forward elimination and back substitution
- Numerical differentiation
- Bisection root-finding
- Harmonic frequency analysis
- Equal-tempered musical-note calculation

## Author

Add your name and course information here.

## License

No license has been added yet.
