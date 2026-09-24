import os
import numpy as np
import matplotlib.pyplot as plt
import math


# ============================================================
# SETTINGS
# ============================================================

SAMPLE_RATE = 44100

START_TIME = 7.4
END_TIME = 12.0


# ============================================================
# FAST FOURIER TRANSFORM
# ============================================================

def FastFT(f, N):

    m = math.log2(N)

    # -------------------------------
    # Base case
    # -------------------------------

    if m == 0:

        F = f

    # -------------------------------
    # Recursive case
    # -------------------------------

    else:

        g = np.zeros(
            N // 2,
            dtype=complex
        )

        h = np.zeros(
            N // 2,
            dtype=complex
        )

        # W_N

        W = np.exp(
            2j * np.pi / N
        )

        for n in range(N // 2):

            g[n] = (
                f[n]
                + f[n + N // 2]
            )

            h[n] = (
                f[n]
                - f[n + N // 2]
            ) * W ** (-n)

        # Recursive calls

        G = FastFT(
            g,
            N // 2
        )

        H = FastFT(
            h,
            N // 2
        )

        # Combine

        F = np.zeros(
            N,
            dtype=complex
        )

        for j in range(N // 2):

            F[2 * j] = (
                G[j] / 2
            )

            F[2 * j + 1] = (
                H[j] / 2
            )

    return F


# ============================================================
# LOAD RECORDING
# ============================================================

file_path = os.path.join(
    os.path.dirname(
        os.path.abspath(__file__)
    ),
    "recording.npy"
)

audio = np.load(
    file_path
)

print(
    "Complete recording loaded."
)

original_samples = len(audio)

print(
    "Total samples:",
    original_samples
)

print(
    "Total duration:",
    original_samples / SAMPLE_RATE,
    "seconds"
)


# ============================================================
# SELECT RECORDING INTERVAL
# ============================================================

start_sample = int(
    START_TIME * SAMPLE_RATE
)

end_sample = int(
    END_TIME * SAMPLE_RATE
)

audio = audio[
    start_sample:end_sample
]

print()
print(
    "Selected section:"
)

print(
    "Start time:",
    START_TIME,
    "seconds"
)

print(
    "End time:",
    END_TIME,
    "seconds"
)

print(
    "Selected duration:",
    len(audio) / SAMPLE_RATE,
    "seconds"
)


# ============================================================
# ZERO PADDING
# ============================================================

original_length = len(audio)

N = 2 ** math.ceil(
    math.log2(original_length)
)

padded_audio = np.zeros(N)

padded_audio[
    :original_length
] = audio

audio = padded_audio

print()
print(
    "Zero padding:"
)

print(
    "Original samples:",
    original_length
)

print(
    "FFT size:",
    N
)

print(
    "Zeros added:",
    N - original_length
)


# ============================================================
# APPLY FAST FOURIER TRANSFORM
# ============================================================

F = FastFT(
    audio,
    N
)


# ============================================================
# FREQUENCY AXIS
# ============================================================

frequencies = (
    np.arange(N)
    * SAMPLE_RATE
    / N
)


# ============================================================
# MAGNITUDE
# ============================================================

magnitude = np.abs(F)


# ============================================================
# POSITIVE FREQUENCY DATA
# ============================================================

x = frequencies[
    :N // 2
]

y = magnitude[
    :N // 2
]

n = len(x)


# ============================================================
# NATURAL CUBIC SPLINE
# ============================================================


# ------------------------------------------------------------
# STEP 1: CALCULATE h_i
# ------------------------------------------------------------

h = np.zeros(
    n - 1
)

for i in range(n - 1):

    h[i] = (
        x[i + 1]
        - x[i]
    )


# ------------------------------------------------------------
# STEP 2: CALCULATE y'_i
# ------------------------------------------------------------

yp = np.zeros(
    n - 1
)

for i in range(n - 1):

    yp[i] = (
        (y[i + 1] - y[i])
        / h[i]
    )


# ============================================================
# STEP 3: BUILD TRIDIAGONAL SYSTEM
# ============================================================

lower = np.zeros(
    n - 1
)

diagonal = np.zeros(
    n
)

upper = np.zeros(
    n - 1
)

rhs = np.zeros(
    n
)


# ------------------------------------------------------------
# LEFT NATURAL BOUNDARY
# ------------------------------------------------------------

diagonal[0] = 2

upper[0] = 1

rhs[0] = (
    3 * yp[0]
)


# ------------------------------------------------------------
# INTERIOR NODES
# ------------------------------------------------------------

for i in range(
    1,
    n - 1
):

    lower[i - 1] = (
        h[i - 1]
    )

    diagonal[i] = (
        2
        * (
            h[i - 1]
            + h[i]
        )
    )

    upper[i] = (
        h[i]
    )

    rhs[i] = (
        3
        * (
            h[i]
            * yp[i - 1]
            +
            h[i - 1]
            * yp[i]
        )
    )


# ------------------------------------------------------------
# RIGHT NATURAL BOUNDARY
# ------------------------------------------------------------

lower[n - 2] = 1

diagonal[n - 1] = 2

rhs[n - 1] = (
    3
    * yp[n - 2]
)


# ============================================================
# STEP 4: SOLVE TRIDIAGONAL SYSTEM
# ============================================================

# Forward elimination

for i in range(
    1,
    n
):

    factor = (
        lower[i - 1]
        /
        diagonal[i - 1]
    )

    diagonal[i] = (
        diagonal[i]
        -
        factor
        * upper[i - 1]
    )

    rhs[i] = (
        rhs[i]
        -
        factor
        * rhs[i - 1]
    )


# Back substitution

s = np.zeros(
    n
)

s[n - 1] = (
    rhs[n - 1]
    /
    diagonal[n - 1]
)

for i in range(
    n - 2,
    -1,
    -1
):

    s[i] = (
        rhs[i]
        -
        upper[i]
        * s[i + 1]
    ) / diagonal[i]


# ============================================================
# STEP 5: CALCULATE CUBIC COEFFICIENTS
# ============================================================

a = np.zeros(
    n - 1
)

b = np.zeros(
    n - 1
)

c = np.zeros(
    n - 1
)

d = np.zeros(
    n - 1
)


for i in range(
    n - 1
):

    a[i] = y[i]

    b[i] = s[i]

    c[i] = (
        3 * yp[i]
        - 2 * s[i]
        - s[i + 1]
    ) / h[i]

    d[i] = (
        s[i + 1]
        + s[i]
        - 2 * yp[i]
    ) / (
        h[i] ** 2
    )


# ============================================================
# STEP 6: PIECEWISE CUBIC SPLINE
# ============================================================

def spline(x_value):

    interval = int(
        (x_value - x[0])
        / h[0]
    )

    if interval < 0:

        interval = 0

    if interval >= n - 1:

        interval = n - 2

    dx = (
        x_value
        - x[interval]
    )

    return (
        a[interval]
        +
        b[interval]
        * dx
        +
        c[interval]
        * dx**2
        +
        d[interval]
        * dx**3
    )


# ============================================================
# STEP 7: DERIVATIVE OF SPLINE
# ============================================================

def spline_derivative(x_value):

    interval = int(
        (x_value - x[0])
        / h[0]
    )

    if interval < 0:

        interval = 0

    if interval >= n - 1:

        interval = n - 2

    dx = (
        x_value
        - x[interval]
    )

    return (
        b[interval]
        +
        2 * c[interval] * dx
        +
        3 * d[interval] * dx**2
    )


# ============================================================
# STEP 8: BISECTION METHOD
# ============================================================

def bisection(
    function,
    left,
    right,
    tolerance
):

    f_left = function(
        left
    )

    f_right = function(
        right
    )

    if (
        f_left
        * f_right
        > 0
    ):

        return None

    while (
        abs(right - left)
        > tolerance
    ):

        middle = (
            left + right
        ) / 2

        f_middle = function(
            middle
        )

        if f_middle == 0:

            return middle

        if (
            f_left
            * f_middle
            < 0
        ):

            right = middle

            f_right = (
                f_middle
            )

        else:

            left = middle

            f_left = (
                f_middle
            )

    return (
        left + right
    ) / 2


# ============================================================
# STEP 9: FIND CANDIDATE INTERVALS
# ============================================================

candidate_intervals = []

for i in range(
    n - 1
):

    left = x[i]

    right = x[i + 1]

    derivative_left = (
        spline_derivative(
            left
        )
    )

    derivative_right = (
        spline_derivative(
            right
        )
    )

    # Increasing -> decreasing
    # means local maximum

    if (
        derivative_left > 0
        and
        derivative_right < 0
    ):

        candidate_intervals.append(
            (
                left,
                right
            )
        )


# ============================================================
# STEP 10: BISECTION
# ============================================================

bisection_tolerance = 1e-6

stationary_points = []

for interval in (
    candidate_intervals
):

    left = interval[0]

    right = interval[1]

    root = bisection(
        spline_derivative,
        left,
        right,
        bisection_tolerance
    )

    if root is not None:

        stationary_points.append(
            root
        )


# ============================================================
# STEP 11: EVALUATE STATIONARY POINTS
# ============================================================

stationary_values = []

for frequency in (
    stationary_points
):

    stationary_values.append(
        spline(frequency)
    )


# ============================================================
# STEP 12: FIND GLOBAL MAXIMUM
# ============================================================

if len(
    stationary_points
) == 0:

    print()
    print(
        "No local maxima were found."
    )

else:

    largest_index = 0

    for i in range(
        1,
        len(stationary_points)
    ):

        if (
            stationary_values[i]
            >
            stationary_values[
                largest_index
            ]
        ):

            largest_index = i


    global_max_frequency = (
        stationary_points[
            largest_index
        ]
    )

    global_max_magnitude = (
        stationary_values[
            largest_index
        ]
    )


    # ========================================================
    # STEP 13: PRINT GLOBAL MAXIMUM
    # ========================================================

    print()
    print(
        "========================================"
    )

    print(
        "GLOBAL MAXIMUM"
    )

    print(
        "========================================"
    )

    print(
        "Frequency:",
        global_max_frequency,
        "Hz"
    )

    print(
        "Magnitude:",
        global_max_magnitude
    )


    # ========================================================
    # STEP 14: FIND GLOBAL MAXIMUM
    # WITHIN EACH HARMONIC RANGE
    # ========================================================

    relative_tolerance = 0.01

    harmonic_peaks = []


    for k in range(
        2,
        5
    ):

        # Target frequency

        target_frequency = (
            k
            * global_max_frequency
        )


        # +/- 1% of kf0

        tolerance_frequency = (
            relative_tolerance
            * target_frequency
        )


        lower_bound = (
            target_frequency
            -
            tolerance_frequency
        )

        upper_bound = (
            target_frequency
            +
            tolerance_frequency
        )


        # ----------------------------------------------------
        # Find the highest-magnitude local maximum
        # within this frequency range
        # ----------------------------------------------------

        highest_peak_index = None


        for i in range(
            len(stationary_points)
        ):

            frequency = (
                stationary_points[i]
            )


            if (
                lower_bound
                <= frequency
                <= upper_bound
            ):

                if (
                    highest_peak_index
                    is None
                    or
                    stationary_values[i]
                    >
                    stationary_values[
                        highest_peak_index
                    ]
                ):

                    highest_peak_index = i


        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        if (
            highest_peak_index
            is not None
        ):

            harmonic_peaks.append(
                (
                    k,
                    stationary_points[
                        highest_peak_index
                    ],
                    stationary_values[
                        highest_peak_index
                    ],
                    target_frequency,
                    lower_bound,
                    upper_bound
                )
            )


    # ========================================================
    # STEP 15: PRINT HARMONIC RESULTS
    # ========================================================

    print()
    print(
        "========================================"
    )

    print(
        "HARMONIC GLOBAL MAXIMA"
    )

    print(
        "========================================"
    )


    for harmonic in (
        harmonic_peaks
    ):

        k = harmonic[0]

        frequency = harmonic[1]

        magnitude_value = harmonic[2]

        target_frequency = harmonic[3]

        lower_bound = harmonic[4]

        upper_bound = harmonic[5]


        print()

        print(
            "k =",
            k
        )

        print(
            "Target frequency:",
            target_frequency,
            "Hz"
        )

        print(
            "Allowed range:",
            lower_bound,
            "Hz to",
            upper_bound,
            "Hz"
        )

        print(
            "Selected local maximum:",
            frequency,
            "Hz"
        )

        print(
            "Magnitude:",
            magnitude_value
        )


    # ========================================================
    # STEP 16: REPORT MISSING HARMONICS
    # ========================================================

    found_harmonics = []

    for harmonic in (
        harmonic_peaks
    ):

        found_harmonics.append(
            harmonic[0]
        )


    for k in range(
        2,
        5
    ):

        if k not in found_harmonics:

            target_frequency = (
                k
                * global_max_frequency
            )

            tolerance_frequency = (
                relative_tolerance
                * target_frequency
            )

            print()

            print(
                "k =",
                k,
                ": No local maximum found "
                "within +/- 1% of",
                target_frequency,
                "Hz"
            )


    # ========================================================
    # STEP 17: CREATE SMOOTH SPLINE FOR PLOT
    # ========================================================

    spline_x = np.linspace(
        0,
        2000,
        100000
    )

    spline_y = np.zeros(
        len(spline_x)
    )


    for i in range(
        len(spline_x)
    ):

        spline_y[i] = spline(
            spline_x[i]
        )


    # ========================================================
    # STEP 18: PLOT
    # ========================================================

    plt.figure(
        figsize=(12, 6)
    )


    # --------------------------------------------------------
    # Cubic spline
    # --------------------------------------------------------

    plt.plot(
        spline_x,
        spline_y,
        label="Cubic spline"
    )


    # --------------------------------------------------------
    # Global maximum
    # --------------------------------------------------------

    plt.plot(
        global_max_frequency,
        global_max_magnitude,
        "o",
        label="Global maximum"
    )


    # --------------------------------------------------------
    # Harmonic maxima
    # --------------------------------------------------------

    for harmonic in (
        harmonic_peaks
    ):

        k = harmonic[0]

        frequency = harmonic[1]

        magnitude_value = harmonic[2]


        plt.plot(
            frequency,
            magnitude_value,
            "o"
        )


        plt.annotate(
            "k = "
            + str(k)
            + "\n"
            + str(
                round(
                    frequency,
                    2
                )
            )
            + " Hz",
            (
                frequency,
                magnitude_value
            ),
            xytext=(10, 10),
            textcoords="offset points"
        )


    # --------------------------------------------------------
    # Label global maximum
    # --------------------------------------------------------

    plt.annotate(
        "Global max\n"
        + str(
            round(
                global_max_frequency,
                2
            )
        )
        + " Hz",
        (
            global_max_frequency,
            global_max_magnitude
        ),
        xytext=(10, 10),
        textcoords="offset points"
    )


    # --------------------------------------------------------
    # Plot settings
    # --------------------------------------------------------

    plt.xlabel(
        "Frequency (Hz)"
    )

    plt.ylabel(
        "Magnitude"
    )

    plt.title(
        "Cubic Spline with Global Maximum "
        "and Harmonic Maxima"
    )

    plt.xlim(
        0,
        2000
    )

    plt.legend()

    plt.grid(
        True
    )

    plt.show()

# ============================================================
# STEP 19: MUSICAL NOTE IDENTIFICATION
# ============================================================

# Standard equal-tempered tuning:
# A4 = 440 Hz

REFERENCE_FREQUENCY = 440.0

note_names = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

note_frequencies = []

# MIDI notes 21 through 108 correspond to A0 through C8
for midi_number in range(21, 109):

    frequency = (
        REFERENCE_FREQUENCY
        * 2 ** ((midi_number - 69) / 12)
    )

    note_index = midi_number % 12
    octave = (midi_number // 12) - 1

    note_name = (
        note_names[note_index]
        + str(octave)
    )

    note_frequencies.append(
        (note_name, frequency)
    )


# ============================================================
# IDENTIFY THE CLOSEST MUSICAL NOTE
# ============================================================

detected_frequency = global_max_frequency

closest_note = None
closest_frequency = None
smallest_difference = float("inf")

for note_name, note_frequency in note_frequencies:

    difference = abs(
        detected_frequency - note_frequency
    )

    if difference < smallest_difference:

        smallest_difference = difference
        closest_note = note_name
        closest_frequency = note_frequency


# ============================================================
# CALCULATE FREQUENCY ERROR
# ============================================================

frequency_error = (
    detected_frequency - closest_frequency
)

percentage_error = (
    abs(frequency_error)
    / closest_frequency
) * 100

cents_difference = (
    1200
    * math.log2(
        detected_frequency
        / closest_frequency
    )
)


# ============================================================
# CLASSIFY THE NOTE MATCH
# ============================================================

absolute_cents = abs(cents_difference)

if absolute_cents <= 10:

    note_accuracy = "Very close match"

elif absolute_cents <= 25:

    note_accuracy = "Close match"

elif absolute_cents <= 50:

    note_accuracy = "Moderate deviation"

else:

    note_accuracy = "Large deviation"


# ============================================================
# DISPLAY MUSICAL NOTE IDENTIFICATION
# ============================================================

print()
print("========================================")
print("MUSICAL NOTE IDENTIFICATION")
print("========================================")

print(
    "Detected frequency:",
    round(detected_frequency, 2),
    "Hz"
)

print(
    "Identified note:",
    closest_note
)

print(
    "Reference frequency:",
    round(closest_frequency, 2),
    "Hz"
)

print(
    "Frequency error:",
    round(frequency_error, 2),
    "Hz"
)

print(
    "Percentage error:",
    round(percentage_error, 2),
    "%"
)

print(
    "Cents difference:",
    round(cents_difference, 2),
    "cents"
)

print(
    "Note accuracy:",
    note_accuracy
)

print("========================================")
