import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths


# ============================================================
# Configuration
# ============================================================


@dataclass(frozen=True)
class AnalysisConfig:
    """
    Configuration for exploratory ROI-based frequency analysis.

    Frequencies are expressed in cycles/pixel.
    """

    # Each ROI occupies this fraction of image height and width.
    roi_fraction: float = 0.25

    # Fractional overlap between adjacent ROIs.
    overlap: float = 0.50

    # Maximum radial frequency to analyse.
    max_frequency: float = 0.50

    # Broad exploratory frequency range for automatic peak detection.
    candidate_low: float = 0.02 # 50 pixels
    candidate_high: float = 1 # 1 pixel

    # Gaussian smoothing used to estimate the broad spectral background.
    background_sigma: float = 5.0

    # Minimum peak prominence in detrended log-power units.
    min_prominence: float = 0.01

    # Minimum peak width, measured in radial-frequency bins.
    min_width_bins: float = 1.0

    def validate(self) -> None:
        if not 0 < self.roi_fraction <= 1:
            raise ValueError(
                "roi_fraction must satisfy 0 < roi_fraction <= 1."
            )

        if not 0 <= self.overlap < 1:
            raise ValueError(
                "overlap must satisfy 0 <= overlap < 1."
            )

        if not 0 < self.max_frequency <= 0.5:
            raise ValueError(
                "max_frequency must satisfy 0 < max_frequency <= 0.5."
            )

        if not 0 < self.candidate_low < self.candidate_high:
            raise ValueError(
                "candidate_low must be smaller than candidate_high."
            )

        if self.candidate_high > self.max_frequency:
            raise ValueError(
                "candidate_high cannot exceed max_frequency."
            )

        if self.background_sigma <= 0:
            raise ValueError(
                "background_sigma must be positive."
            )

        if self.min_prominence < 0:
            raise ValueError(
                "min_prominence cannot be negative."
            )

        if self.min_width_bins <= 0:
            raise ValueError(
                "min_width_bins must be positive."
            )


# ============================================================
# Data structures
# ============================================================


@dataclass
class ROIRecord:
    """
    Stores one ROI and its location in the original image.
    """

    roi_id: int
    name: str

    x: int
    y: int

    width: int
    height: int

    original_image: np.ndarray
    float_image: np.ndarray


@dataclass
class PeakResult:
    """
    Stores automatic peak-detection results for one ROI.
    """

    valid: bool
    reason: str

    selected_peak_frequency: float | None = None
    selected_spacing_pixels: float | None = None

    left_frequency: float | None = None
    right_frequency: float | None = None

    prominence: float | None = None
    width_bins: float | None = None
    width_frequency: float | None = None

    all_peak_frequencies: list[float] | None = None
    all_peak_prominences: list[float] | None = None


# ============================================================
# Image loading
# ============================================================


def load_image(
    image_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load one averaged, single-frame, two-dimensional TIFF image.

    Returns
    -------
    original_image:
        Image in its original TIFF data type.

    float_image:
        Float64 copy used for FFT and numerical calculations.
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image does not exist: {image_path.resolve()}"
        )

    original_image = tifffile.imread(image_path)

    # Check that the image is a single two-dimensional frame.
    if original_image.ndim != 2:
        raise ValueError(
            "Expected one two-dimensional averaged image, "
            f"but received shape {original_image.shape}."
        )

    float_image = original_image.astype(np.float64)

    if not np.all(np.isfinite(float_image)):
        raise ValueError(
            "Image contains NaN or infinite values."
        )

    if float_image.max() <= float_image.min():
        raise ValueError(
            "Image contains no usable intensity variation."
        )

    return original_image, float_image


# ============================================================
# ROI extraction
# ============================================================


def calculate_roi_positions(
    image_shape: tuple[int, int],
    roi_fraction: float,
    overlap: float,
) -> tuple[list[int], list[int], int, int]:
    """
    Calculate all overlapping ROI starting positions.
    """
    image_height, image_width = image_shape

    roi_height = max(
        8,
        int(round(image_height * roi_fraction)),
    )

    roi_width = max(
        8,
        int(round(image_width * roi_fraction)),
    )

    step_y = max(
        1,
        int(round(roi_height * (1.0 - overlap))),
    )

    step_x = max(
        1,
        int(round(roi_width * (1.0 - overlap))),
    )

    y_positions = list(
        range(
            0,
            image_height - roi_height + 1,
            step_y,
        )
    )

    x_positions = list(
        range(
            0,
            image_width - roi_width + 1,
            step_x,
        )
    )

    if not y_positions or not x_positions:
        raise ValueError(
            "The calculated ROI is larger than the input image."
        )

    # Ensure that the final ROIs reach the bottom and right boundaries.
    final_y = image_height - roi_height
    final_x = image_width - roi_width

    if y_positions[-1] != final_y:
        y_positions.append(final_y)

    if x_positions[-1] != final_x:
        x_positions.append(final_x)

    return (
        y_positions,
        x_positions,
        roi_height,
        roi_width,
    )


def extract_overlapping_rois(
    original_image: np.ndarray,
    float_image: np.ndarray,
    image_name: str,
    roi_fraction: float,
    overlap: float,
) -> list[ROIRecord]:
    """
    Divide an image into overlapping ROIs.

    ROI names are generated as:

        corrected_A1
        corrected_A2
        corrected_A3
        ...
    """
    (
        y_positions,
        x_positions,
        roi_height,
        roi_width,
    ) = calculate_roi_positions(
        image_shape=float_image.shape,
        roi_fraction=roi_fraction,
        overlap=overlap,
    )

    roi_records: list[ROIRecord] = []

    roi_number = 1

    for y in y_positions:
        for x in x_positions:
            roi_name = f"{image_name}{roi_number}"

            original_roi = original_image[
                y:y + roi_height,
                x:x + roi_width,
            ]

            float_roi = float_image[
                y:y + roi_height,
                x:x + roi_width,
            ]

            roi_records.append(
                ROIRecord(
                    roi_id=roi_number,
                    name=roi_name,
                    x=x,
                    y=y,
                    width=roi_width,
                    height=roi_height,
                    original_image=original_roi,
                    float_image=float_roi,
                )
            )

            roi_number += 1

    return roi_records


def check_basic_roi_quality(
    roi: np.ndarray,
) -> tuple[bool, str]:
    """
    Reject only technically unusable ROIs.

    This function does not decide whether photoreceptors are visible.
    """
    if roi.ndim != 2:
        return False, "ROI is not two-dimensional"

    if not np.all(np.isfinite(roi)):
        return False, "ROI contains NaN or infinite values"

    if roi.max() <= roi.min():
        return False, "ROI contains no intensity variation"

    if roi.std() <= 1e-8:
        return False, "ROI standard deviation is negligible"

    return True, "valid"


# ============================================================
# FFT and radial profile
# ============================================================


def create_hann_window(
    height: int,
    width: int,
) -> np.ndarray:
    """
    Create a matched two-dimensional Hann window.
    """
    window_y = np.hanning(height)
    window_x = np.hanning(width)

    return np.outer(window_y, window_x)


def compute_power_spectrum(
    roi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate the centred two-dimensional FFT power spectrum.

    Processing:
        ROI
        -> subtract mean
        -> apply 2D Hann window
        -> FFT
        -> FFT shift
        -> squared magnitude

    Returns
    -------
    centred_roi:
        Mean-subtracted ROI.

    windowed_roi:
        Mean-subtracted ROI multiplied by the Hann window.

    power_spectrum:
        Centred two-dimensional FFT power spectrum.
    """
    roi = np.asarray(
        roi,
        dtype=np.float64,
    )

    centred_roi = roi - roi.mean()

    window = create_hann_window(
        height=roi.shape[0],
        width=roi.shape[1],
    )

    windowed_roi = centred_roi * window

    fft_result = np.fft.fft2(windowed_roi)
    fft_result = np.fft.fftshift(fft_result)

    power_spectrum = np.abs(fft_result) ** 2

    # Compensate for overall Hann-window energy.
    window_energy = np.sum(window**2)

    if window_energy > 0:
        power_spectrum = (
            power_spectrum / window_energy
        )

    return (
        centred_roi,
        windowed_roi,
        power_spectrum,
    )


def radial_average(
    power_spectrum: np.ndarray,
    max_frequency: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a 2D power spectrum into an angle-averaged radial profile.

    Frequency units are cycles/pixel.
    """
    height, width = power_spectrum.shape

    frequency_y = np.fft.fftshift(
        np.fft.fftfreq(height)
    )

    frequency_x = np.fft.fftshift(
        np.fft.fftfreq(width)
    )

    frequency_x_grid, frequency_y_grid = np.meshgrid(
        frequency_x,
        frequency_y,
    )

    radial_frequency = np.sqrt(
        frequency_x_grid**2
        + frequency_y_grid**2
    )

    number_of_bins = min(height, width) // 2

    if number_of_bins < 3:
        raise ValueError(
            "ROI is too small to construct a radial profile."
        )

    bin_edges = np.linspace(
        0.0,
        max_frequency,
        number_of_bins + 1,
    )

    bin_centres = 0.5 * (
        bin_edges[:-1]
        + bin_edges[1:]
    )

    radial_power = np.full(
        number_of_bins,
        np.nan,
        dtype=np.float64,
    )

    for index in range(number_of_bins):
        current_mask = (
            (radial_frequency >= bin_edges[index])
            & (
                radial_frequency
                < bin_edges[index + 1]
            )
        )

        if np.any(current_mask):
            radial_power[index] = np.mean(
                power_spectrum[current_mask]
            )

    valid_mask = np.isfinite(radial_power)

    return (
        bin_centres[valid_mask],
        radial_power[valid_mask],
    )


# ============================================================
# Background removal and peak detection
# ============================================================


def remove_frequency_background(
    radial_power: np.ndarray,
    background_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate and remove the slowly varying spectral background.

    The logarithm is used because FFT power spans a large
    numerical dynamic range.
    """
    radial_power = np.asarray(
        radial_power,
        dtype=np.float64,
    )

    epsilon = np.finfo(np.float64).eps

    log_power = np.log10(
        radial_power + epsilon
    )

    background = gaussian_filter1d(
        log_power,
        sigma=background_sigma,
    )

    residual = log_power - background

    return (
        log_power,
        background,
        residual,
    )

'''
def detect_automatic_peak(
    frequency: np.ndarray,
    residual: np.ndarray,
    config: AnalysisConfig,
) -> PeakResult:
    """
    Detect all candidate peaks and select the peak with the
    greatest prominence.

    This produces an automatic candidate peak. It does not
    prove that the peak originates from photoreceptors.
    """
    candidate_mask = (
        (frequency >= config.candidate_low)
        & (frequency <= config.candidate_high)
    )

    candidate_frequency = frequency[
        candidate_mask
    ]

    candidate_residual = residual[
        candidate_mask
    ]

    if candidate_frequency.size < 3:
        return PeakResult(
            valid=False,
            reason="Too few samples inside candidate range",
            all_peak_frequencies=[],
            all_peak_prominences=[],
        )

    peak_indices, properties = find_peaks(
        candidate_residual,
        prominence=config.min_prominence,
        width=config.min_width_bins,
    )

    if peak_indices.size == 0:
        return PeakResult(
            valid=False,
            reason="No peak satisfied the detection criteria",
            all_peak_frequencies=[],
            all_peak_prominences=[],
        )

    all_peak_frequencies = candidate_frequency[
        peak_indices
    ]

    all_peak_prominences = properties[
        "prominences"
    ]

    # Select the candidate peak having the greatest prominence.
    selected_position = int(
        np.argmax(all_peak_prominences)
    )

    selected_peak_index = int(
        peak_indices[selected_position]
    )

    selected_peak_frequency = float(
        candidate_frequency[selected_peak_index]
    )

    selected_prominence = float(
        all_peak_prominences[selected_position]
    )

    widths, _, left_ips, right_ips = peak_widths(
        candidate_residual,
        [selected_peak_index],
        rel_height=0.5,
    )

    candidate_indices = np.arange(
        candidate_frequency.size
    )

    left_frequency = float(
        np.interp(
            left_ips[0],
            candidate_indices,
            candidate_frequency,
        )
    )

    right_frequency = float(
        np.interp(
            right_ips[0],
            candidate_indices,
            candidate_frequency,
        )
    )

    width_frequency = (
        right_frequency - left_frequency
    )

    frequency_step = float(
        candidate_frequency[1]
        - candidate_frequency[0]
    )

    # Peaks touching the search boundary are unreliable because
    # their true centre may lie outside the search interval.
    if (
        selected_peak_frequency
        <= config.candidate_low + frequency_step
    ):
        return PeakResult(
            valid=False,
            reason="Selected peak is too close to lower search boundary",
            all_peak_frequencies=(
                all_peak_frequencies.tolist()
            ),
            all_peak_prominences=(
                all_peak_prominences.tolist()
            ),
        )

    if (
        selected_peak_frequency
        >= config.candidate_high - frequency_step
    ):
        return PeakResult(
            valid=False,
            reason="Selected peak is too close to upper search boundary",
            all_peak_frequencies=(
                all_peak_frequencies.tolist()
            ),
            all_peak_prominences=(
                all_peak_prominences.tolist()
            ),
        )

    return PeakResult(
        valid=True,
        reason="Most prominent candidate peak selected",
        selected_peak_frequency=(
            selected_peak_frequency
        ),
        selected_spacing_pixels=(
            1.0 / selected_peak_frequency
        ),
        left_frequency=left_frequency,
        right_frequency=right_frequency,
        prominence=selected_prominence,
        width_bins=float(widths[0]),
        width_frequency=float(width_frequency),
        all_peak_frequencies=(
            all_peak_frequencies.tolist()
        ),
        all_peak_prominences=(
            all_peak_prominences.tolist()
        ),
    )

'''

# ============================================================
# File saving
# ============================================================


def save_display_image(
    image: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    """
    Save a contrast-adjusted display copy without changing
    the numerical image used for processing.
    """
    display_low, display_high = np.percentile(
        image,
        [1, 99],
    )

    figure, axis = plt.subplots(
        figsize=(7, 7)
    )

    axis.imshow(
        image,
        cmap="gray",
        vmin=display_low,
        vmax=display_high,
    )

    axis.set_title(title)
    axis.axis("off")

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_roi_grid(
    image: np.ndarray,
    roi_records: list[ROIRecord],
    output_path: Path,
) -> None:
    """
    Draw all ROI boundaries on the original image.
    """
    display_low, display_high = np.percentile(
        image,
        [1, 99],
    )

    figure, axis = plt.subplots(
        figsize=(10, 10)
    )

    axis.imshow(
        image,
        cmap="gray",
        vmin=display_low,
        vmax=display_high,
    )

    for record in roi_records:
        rectangle = patches.Rectangle(
            (record.x, record.y),
            record.width,
            record.height,
            linewidth=0.7,
            edgecolor="red",
            facecolor="none",
            alpha=0.55,
        )

        axis.add_patch(rectangle)

        axis.text(
            record.x + record.width / 2,
            record.y + record.height / 2,
            str(record.roi_id),
            horizontalalignment="center",
            verticalalignment="center",
            fontsize=7,
            bbox={
                "facecolor": "white",
                "alpha": 0.55,
                "edgecolor": "none",
            },
        )

    axis.set_title(
        f"Overlapping ROI grid: {len(roi_records)} ROIs"
    )

    axis.axis("off")

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_roi_profile_csv(
    roi_name: str,
    frequency: np.ndarray,
    radial_power: np.ndarray,
    log_power: np.ndarray,
    background: np.ndarray,
    residual: np.ndarray,
    output_path: Path,
) -> None:
    """
    Save the numerical frequency profile for manual checking.
    """
    profile_dataframe = pd.DataFrame(
        {
            "roi_name": roi_name,
            "frequency_cycles_per_pixel": frequency,
            "spacing_pixels": np.where(
                frequency > 0,
                1.0 / frequency,
                np.nan,
            ),
            "radial_power": radial_power,
            "log10_radial_power": log_power,
            "estimated_background": background,
            "detrended_log_power": residual,
        }
    )

    profile_dataframe.to_csv(
        output_path,
        index=False,
    )


def save_roi_result_json(
    roi_record: ROIRecord,
    peak_result: PeakResult,
    output_path: Path,
) -> None:
    """
    Save one ROI's location and automatic peak result.
    """
    output_data = {
        "roi_id": roi_record.roi_id,
        "roi_name": roi_record.name,
        "x": roi_record.x,
        "y": roi_record.y,
        "width": roi_record.width,
        "height": roi_record.height,
        "automatic_peak_result": asdict(
            peak_result
        ),
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            output_data,
            output_file,
            indent=4,
            ensure_ascii=False,
        )


def save_roi_diagnostics(
    roi_record: ROIRecord,
    centred_roi: np.ndarray,
    windowed_roi: np.ndarray,
    power_spectrum: np.ndarray,
    frequency: np.ndarray,
    radial_power: np.ndarray,
    log_power: np.ndarray,
    background: np.ndarray,
    residual: np.ndarray,
    peak_result: PeakResult,
    config: AnalysisConfig,
    output_path: Path,
) -> None:
    """
    Save a complete diagnostic figure for one ROI.

    The figure contains:
        1. Raw ROI
        2. Mean-subtracted ROI
        3. Hann-windowed ROI
        4. FFT power spectrum
        5. Radial power profile
        6. Detrended profile and automatically detected peaks
    """
    figure, axes = plt.subplots(
        3,
        2,
        figsize=(14, 16),
    )

    display_low, display_high = np.percentile(
        roi_record.float_image,
        [1, 99],
    )

    # --------------------------------------------------------
    # Raw ROI
    # --------------------------------------------------------

    axes[0, 0].imshow(
        roi_record.float_image,
        cmap="gray",
        vmin=display_low,
        vmax=display_high,
    )

    axes[0, 0].set_title(
        f"{roi_record.name}: raw ROI"
    )

    axes[0, 0].axis("off")

    # --------------------------------------------------------
    # Mean-subtracted ROI
    # --------------------------------------------------------

    centred_limit = np.percentile(
        np.abs(centred_roi),
        99,
    )

    axes[0, 1].imshow(
        centred_roi,
        cmap="gray",
        vmin=-centred_limit,
        vmax=centred_limit,
    )

    axes[0, 1].set_title(
        "Mean-subtracted ROI"
    )

    axes[0, 1].axis("off")

    # --------------------------------------------------------
    # Hann-windowed ROI
    # --------------------------------------------------------

    window_limit = np.percentile(
        np.abs(windowed_roi),
        99,
    )

    axes[1, 0].imshow(
        windowed_roi,
        cmap="gray",
        vmin=-window_limit,
        vmax=window_limit,
    )

    axes[1, 0].set_title(
        "Mean-subtracted ROI × Hann window"
    )

    axes[1, 0].axis("off")

    # --------------------------------------------------------
    # FFT power spectrum
    # --------------------------------------------------------

    axes[1, 1].imshow(
        np.log1p(power_spectrum),
        cmap="gray",
    )

    axes[1, 1].set_title(
        "Log FFT power spectrum"
    )

    axes[1, 1].axis("off")

    # --------------------------------------------------------
    # Radial power and estimated background
    # --------------------------------------------------------

    axes[2, 0].plot(
        frequency,
        log_power,
        label="Log radial power",
    )

    axes[2, 0].plot(
        frequency,
        background,
        label="Estimated background",
    )

    axes[2, 0].axvspan(
        config.candidate_low,
        config.candidate_high,
        alpha=0.15,
        label="Automatic search range",
    )

    axes[2, 0].set_xlabel(
        "Spatial frequency (cycles/pixel)"
    )

    axes[2, 0].set_ylabel(
        "Log10 radial power"
    )

    axes[2, 0].set_title(
        "Radial FFT profile"
    )

    axes[2, 0].legend()

    # --------------------------------------------------------
    # Detrended profile and all candidate peaks
    # --------------------------------------------------------

    axes[2, 1].plot(
        frequency,
        residual,
        label="Detrended profile",
    )

    axes[2, 1].axvspan(
        config.candidate_low,
        config.candidate_high,
        alpha=0.15,
        label="Search range",
    )

    if peak_result.all_peak_frequencies:
        all_peak_frequencies = np.asarray(
            peak_result.all_peak_frequencies
        )

        all_peak_values = np.interp(
            all_peak_frequencies,
            frequency,
            residual,
        )

        axes[2, 1].scatter(
            all_peak_frequencies,
            all_peak_values,
            marker="x",
            s=60,
            label="All candidate peaks",
        )

    if peak_result.selected_peak_frequency is not None:
        selected_peak_value = float(
            np.interp(
                peak_result.selected_peak_frequency,
                frequency,
                residual,
            )
        )

        axes[2, 1].scatter(
            [peak_result.selected_peak_frequency],
            [selected_peak_value],
            s=100,
            label="Automatically selected peak",
        )

        axes[2, 1].axvline(
            peak_result.selected_peak_frequency,
            linestyle="--",
        )

    if peak_result.left_frequency is not None:
        axes[2, 1].axvline(
            peak_result.left_frequency,
            linestyle=":",
            label="Peak boundaries",
        )

    if peak_result.right_frequency is not None:
        axes[2, 1].axvline(
            peak_result.right_frequency,
            linestyle=":",
        )

    axes[2, 1].set_xlabel(
        "Spatial frequency (cycles/pixel)"
    )

    axes[2, 1].set_ylabel(
        "Detrended log power"
    )

    axes[2, 1].set_title(
        "Automatic peak detection"
    )

    axes[2, 1].legend()

    # --------------------------------------------------------
    # Result text
    # --------------------------------------------------------

    if peak_result.valid:
        result_text = (
            f"{roi_record.name}\n"
            f"Selected frequency: "
            f"{peak_result.selected_peak_frequency:.5f} cycles/pixel\n"
            f"Corresponding spacing: "
            f"{peak_result.selected_spacing_pixels:.3f} pixels\n"
            f"Peak range: "
            f"{peak_result.left_frequency:.5f}–"
            f"{peak_result.right_frequency:.5f} cycles/pixel\n"
            f"Prominence: "
            f"{peak_result.prominence:.5f}\n"
            f"Width: "
            f"{peak_result.width_bins:.3f} bins "
            f"({peak_result.width_frequency:.5f} cycles/pixel)"
        )
    else:
        result_text = (
            f"{roi_record.name}\n"
            f"No valid automatic peak\n"
            f"Reason: {peak_result.reason}"
        )

    figure.suptitle(
        result_text,
        fontsize=13,
    )

    figure.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_peak_map(
    image: np.ndarray,
    roi_records: list[ROIRecord],
    results_dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Draw automatically detected spacing values on the original image.
    """
    display_low, display_high = np.percentile(
        image,
        [1, 99],
    )

    figure, axis = plt.subplots(
        figsize=(11, 10)
    )

    axis.imshow(
        image,
        cmap="gray",
        vmin=display_low,
        vmax=display_high,
    )

    indexed_results = results_dataframe.set_index(
        "roi_id"
    )

    for record in roi_records:
        if record.roi_id not in indexed_results.index:
            continue

        result = indexed_results.loc[
            record.roi_id
        ]

        centre_x = (
            record.x + record.width / 2
        )

        centre_y = (
            record.y + record.height / 2
        )

        rectangle = patches.Rectangle(
            (record.x, record.y),
            record.width,
            record.height,
            linewidth=0.6,
            edgecolor="red",
            facecolor="none",
            alpha=0.4,
        )

        axis.add_patch(rectangle)

        if bool(result["valid"]):
            text = (
                f"{record.roi_id}\n"
                f"{result['selected_spacing_pixels']:.2f}px"
            )
        else:
            text = (
                f"{record.roi_id}\n"
                "No peak"
            )

        axis.text(
            centre_x,
            centre_y,
            text,
            horizontalalignment="center",
            verticalalignment="center",
            fontsize=7,
            bbox={
                "facecolor": "white",
                "alpha": 0.68,
                "edgecolor": "none",
            },
        )

    axis.set_title(
        "Automatically detected dominant spacing for each ROI"
    )

    axis.axis("off")

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_peak_distribution(
    results_dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Save the distribution of valid automatically selected peaks.
    """
    valid_results = results_dataframe[
        results_dataframe["valid"]
    ]

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    if valid_results.empty:
        axis.text(
            0.5,
            0.5,
            "No valid peaks were detected",
            horizontalalignment="center",
            verticalalignment="center",
            transform=axis.transAxes,
        )

        axis.set_axis_off()

    else:
        spacing_values = valid_results[
            "selected_spacing_pixels"
        ].to_numpy()

        number_of_bins = max(
            5,
            min(
                20,
                int(np.sqrt(len(spacing_values))) + 1,
            ),
        )

        axis.hist(
            spacing_values,
            bins=number_of_bins,
        )

        median_spacing = float(
            np.median(spacing_values)
        )

        axis.axvline(
            median_spacing,
            linestyle="--",
            label=(
                f"Median = "
                f"{median_spacing:.3f} pixels"
            ),
        )

        axis.set_xlabel(
            "Automatically detected spacing (pixels)"
        )

        axis.set_ylabel(
            "Number of ROIs"
        )

        axis.set_title(
            "Distribution of automatically detected ROI spacing"
        )

        axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


# ============================================================
# Processing one ROI
# ============================================================


def process_single_roi(
    roi_record: ROIRecord,
    roi_root_directory: Path,
    config: AnalysisConfig,
) -> dict:
    """
    Process and save all outputs for one ROI.
    """
    roi_directory = (
        roi_root_directory / roi_record.name
    )

    roi_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save original ROI without changing its data type.
    tifffile.imwrite(
        roi_directory
        / f"{roi_record.name}.tif",
        roi_record.original_image,
    )

    basic_valid, basic_reason = (
        check_basic_roi_quality(
            roi_record.float_image
        )
    )

    base_result = {
        "roi_id": roi_record.roi_id,
        "roi_name": roi_record.name,
        "x": roi_record.x,
        "y": roi_record.y,
        "width": roi_record.width,
        "height": roi_record.height,
        "roi_mean": float(
            roi_record.float_image.mean()
        ),
        "roi_standard_deviation": float(
            roi_record.float_image.std()
        ),
        "roi_minimum": float(
            roi_record.float_image.min()
        ),
        "roi_maximum": float(
            roi_record.float_image.max()
        ),
    }

    if not basic_valid:
        peak_result = PeakResult(
            valid=False,
            reason=basic_reason,
            all_peak_frequencies=[],
            all_peak_prominences=[],
        )

        save_roi_result_json(
            roi_record=roi_record,
            peak_result=peak_result,
            output_path=(
                roi_directory
                / f"{roi_record.name}_result.json"
            ),
        )

        return {
            **base_result,
            **peak_result_to_table_row(
                peak_result
            ),
        }

    (
        centred_roi,
        windowed_roi,
        power_spectrum,
    ) = compute_power_spectrum(
        roi_record.float_image
    )

    frequency, radial_power = radial_average(
        power_spectrum=power_spectrum,
        max_frequency=config.max_frequency,
    )

    (
        log_power,
        background,
        residual,
    ) = remove_frequency_background(
        radial_power=radial_power,
        background_sigma=(
            config.background_sigma
        ),
    )

    peak_result = detect_automatic_peak(
        frequency=frequency,
        residual=residual,
        config=config,
    )

    save_roi_profile_csv(
        roi_name=roi_record.name,
        frequency=frequency,
        radial_power=radial_power,
        log_power=log_power,
        background=background,
        residual=residual,
        output_path=(
            roi_directory
            / f"{roi_record.name}_profile.csv"
        ),
    )

    save_roi_result_json(
        roi_record=roi_record,
        peak_result=peak_result,
        output_path=(
            roi_directory
            / f"{roi_record.name}_result.json"
        ),
    )

    save_roi_diagnostics(
        roi_record=roi_record,
        centred_roi=centred_roi,
        windowed_roi=windowed_roi,
        power_spectrum=power_spectrum,
        frequency=frequency,
        radial_power=radial_power,
        log_power=log_power,
        background=background,
        residual=residual,
        peak_result=peak_result,
        config=config,
        output_path=(
            roi_directory
            / f"{roi_record.name}_diagnostics.png"
        ),
    )

    return {
        **base_result,
        **peak_result_to_table_row(
            peak_result
        ),
    }


def peak_result_to_table_row(
    peak_result: PeakResult,
) -> dict:
    """
    Convert PeakResult into fields suitable for a CSV table.
    """
    all_peak_frequencies = (
        peak_result.all_peak_frequencies
        if peak_result.all_peak_frequencies
        is not None
        else []
    )

    all_peak_prominences = (
        peak_result.all_peak_prominences
        if peak_result.all_peak_prominences
        is not None
        else []
    )

    return {
        "valid": peak_result.valid,
        "reason": peak_result.reason,
        "selected_peak_frequency": (
            peak_result.selected_peak_frequency
        ),
        "selected_spacing_pixels": (
            peak_result.selected_spacing_pixels
        ),
        "left_frequency": (
            peak_result.left_frequency
        ),
        "right_frequency": (
            peak_result.right_frequency
        ),
        "prominence": peak_result.prominence,
        "width_bins": peak_result.width_bins,
        "width_frequency": (
            peak_result.width_frequency
        ),
        "number_of_candidate_peaks": len(
            all_peak_frequencies
        ),
        "all_peak_frequencies": json.dumps(
            all_peak_frequencies
        ),
        "all_peak_prominences": json.dumps(
            all_peak_prominences
        ),
    }


# ============================================================
# Full-image pipeline
# ============================================================


def analyse_image(
    image_path: str | Path,
    results_root: str | Path,
    config: AnalysisConfig,
) -> dict:
    """
    Run the full automatic ROI peak-detection workflow.
    """
    config.validate()

    image_path = Path(image_path)
    results_root = Path(results_root)

    image_name = image_path.stem

    image_results_directory = (
        results_root / image_name
    )

    raw_data_directory = (
        image_results_directory / "Raw_data"
    )

    roi_root_directory = (
        image_results_directory / "ROI"
    )

    raw_data_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    roi_root_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_image, float_image = load_image(
        image_path
    )

    # Keep a copy of the original input file.
    copied_raw_path = (
        raw_data_directory / image_path.name
    )

    if (
        image_path.resolve()
        != copied_raw_path.resolve()
    ):
        shutil.copy2(
            image_path,
            copied_raw_path,
        )

    print("=" * 65)
    print("Input image:", image_path.resolve())
    print("Image name:", image_name)
    print("Image shape:", float_image.shape)
    print("Original dtype:", original_image.dtype)
    print("Minimum:", float_image.min())
    print("Maximum:", float_image.max())
    print("Mean:", float_image.mean())
    print("Standard deviation:", float_image.std())
    print("=" * 65)

    roi_records = extract_overlapping_rois(
        original_image=original_image,
        float_image=float_image,
        image_name=image_name,
        roi_fraction=config.roi_fraction,
        overlap=config.overlap,
    )

    print("Number of ROIs:", len(roi_records))
    print(
        "ROI size:",
        (
            roi_records[0].height,
            roi_records[0].width,
        ),
    )

    save_display_image(
        image=float_image,
        output_path=(
            raw_data_directory
            / f"{image_name}_display.png"
        ),
        title=(
            f"{image_name}: raw averaged image"
        ),
    )

    save_roi_grid(
        image=float_image,
        roi_records=roi_records,
        output_path=(
            raw_data_directory
            / f"{image_name}_roi_grid.png"
        ),
    )

    all_results: list[dict] = []

    for index, roi_record in enumerate(
        roi_records,
        start=1,
    ):
        print(
            f"Processing ROI {index}/{len(roi_records)}: "
            f"{roi_record.name}"
        )

        roi_result = process_single_roi(
            roi_record=roi_record,
            roi_root_directory=(
                roi_root_directory
            ),
            config=config,
        )

        all_results.append(
            roi_result
        )

        if roi_result["valid"]:
            print(
                "  Selected frequency:",
                f"{roi_result['selected_peak_frequency']:.5f}",
                "cycles/pixel",
            )

            print(
                "  Corresponding spacing:",
                f"{roi_result['selected_spacing_pixels']:.3f}",
                "pixels",
            )

        else:
            print(
                "  No valid peak:",
                roi_result["reason"],
            )

    results_dataframe = pd.DataFrame(
        all_results
    )

    results_csv_path = (
        image_results_directory
        / f"{image_name}_roi_results.csv"
    )

    results_dataframe.to_csv(
        results_csv_path,
        index=False,
    )

    save_peak_map(
        image=float_image,
        roi_records=roi_records,
        results_dataframe=results_dataframe,
        output_path=(
            image_results_directory
            / f"{image_name}_peak_map.png"
        ),
    )

    save_peak_distribution(
        results_dataframe=results_dataframe,
        output_path=(
            image_results_directory
            / f"{image_name}_peak_distribution.png"
        ),
    )

    summary = create_image_summary(
        image_name=image_name,
        image_shape=float_image.shape,
        results_dataframe=results_dataframe,
        config=config,
    )

    summary_path = (
        image_results_directory
        / f"{image_name}_summary.csv"
    )

    pd.DataFrame(
        [summary]
    ).to_csv(
        summary_path,
        index=False,
    )

    configuration_path = (
        image_results_directory
        / f"{image_name}_configuration.json"
    )

    with configuration_path.open(
        "w",
        encoding="utf-8",
    ) as configuration_file:
        json.dump(
            asdict(config),
            configuration_file,
            indent=4,
        )

    print("\nAnalysis completed")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("=" * 65)
    print(
        "Results saved to:",
        image_results_directory.resolve(),
    )

    return summary


def create_image_summary(
    image_name: str,
    image_shape: tuple[int, int],
    results_dataframe: pd.DataFrame,
    config: AnalysisConfig,
) -> dict:
    """
    Summarise automatic peak results across all ROIs.
    """
    valid_dataframe = results_dataframe[
        results_dataframe["valid"]
    ].copy()

    summary = {
        "image_name": image_name,
        "image_height": image_shape[0],
        "image_width": image_shape[1],
        "roi_fraction": config.roi_fraction,
        "overlap": config.overlap,
        "candidate_low": config.candidate_low,
        "candidate_high": config.candidate_high,
        "background_sigma": (
            config.background_sigma
        ),
        "min_prominence": (
            config.min_prominence
        ),
        "min_width_bins": (
            config.min_width_bins
        ),
        "total_rois": len(
            results_dataframe
        ),
        "valid_rois": len(
            valid_dataframe
        ),
        "valid_fraction": (
            len(valid_dataframe)
            / len(results_dataframe)
        ),
    }

    if valid_dataframe.empty:
        summary.update(
            {
                "median_peak_frequency": np.nan,
                "mean_peak_frequency": np.nan,
                "standard_deviation_peak_frequency": np.nan,
                "median_spacing_pixels": np.nan,
                "mean_spacing_pixels": np.nan,
                "standard_deviation_spacing_pixels": np.nan,
                "empirical_band_low": np.nan,
                "empirical_band_high": np.nan,
            }
        )

        return summary

    peak_frequencies = valid_dataframe[
        "selected_peak_frequency"
    ].to_numpy(
        dtype=np.float64
    )

    spacing_values = valid_dataframe[
        "selected_spacing_pixels"
    ].to_numpy(
        dtype=np.float64
    )

    left_frequencies = valid_dataframe[
        "left_frequency"
    ].to_numpy(
        dtype=np.float64
    )

    right_frequencies = valid_dataframe[
        "right_frequency"
    ].to_numpy(
        dtype=np.float64
    )

    summary.update(
        {
            "median_peak_frequency": float(
                np.median(
                    peak_frequencies
                )
            ),
            "mean_peak_frequency": float(
                np.mean(
                    peak_frequencies
                )
            ),
            "standard_deviation_peak_frequency": float(
                np.std(
                    peak_frequencies,
                    ddof=1,
                )
                if len(peak_frequencies) > 1
                else 0.0
            ),
            "median_spacing_pixels": float(
                np.median(
                    spacing_values
                )
            ),
            "mean_spacing_pixels": float(
                np.mean(
                    spacing_values
                )
            ),
            "standard_deviation_spacing_pixels": float(
                np.std(
                    spacing_values,
                    ddof=1,
                )
                if len(spacing_values) > 1
                else 0.0
            ),
            # Exploratory image-level frequency band.
            "empirical_band_low": float(
                np.percentile(
                    left_frequencies,
                    10,
                )
            ),
            "empirical_band_high": float(
                np.percentile(
                    right_frequencies,
                    90,
                )
            ),
        }
    )

    return summary


# ============================================================
# Command-line interface
# ============================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Automatically extract overlapping ROIs from one "
            "averaged AOSLO image, calculate FFT radial profiles, "
            "detect candidate peaks, and save complete diagnostic outputs."
        )
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to one averaged two-dimensional TIFF image.",
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="Root directory used to save results.",
    )

    parser.add_argument(
        "--roi-fraction",
        type=float,
        default=0.25,
        help=(
            "ROI height and width as fractions of the "
            "full image dimensions."
        ),
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=0.50,
        help="Fractional overlap between adjacent ROIs.",
    )

    parser.add_argument(
        "--candidate-low",
        type=float,
        default=0.02,
        help=(
            "Lower automatic peak-search frequency "
            "in cycles/pixel."
        ),
    )

    parser.add_argument(
        "--candidate-high",
        type=float,
        default=0.45,
        help=(
            "Upper automatic peak-search frequency "
            "in cycles/pixel."
        ),
    )

    parser.add_argument(
        "--background-sigma",
        type=float,
        default=5.0,
        help=(
            "Gaussian sigma used to estimate the "
            "slowly varying log-spectrum background."
        ),
    )

    parser.add_argument(
        "--min-prominence",
        type=float,
        default=0.01,
        help=(
            "Minimum prominence required for a "
            "candidate spectral peak."
        ),
    )

    parser.add_argument(
        "--min-width-bins",
        type=float,
        default=1.0,
        help=(
            "Minimum candidate peak width measured "
            "in radial-frequency bins."
        ),
    )

    return parser


def main() -> None:
    parser = build_parser()
    arguments = parser.parse_args()

    config = AnalysisConfig(
        roi_fraction=arguments.roi_fraction,
        overlap=arguments.overlap,
        candidate_low=arguments.candidate_low,
        candidate_high=arguments.candidate_high,
        background_sigma=(
            arguments.background_sigma
        ),
        min_prominence=(
            arguments.min_prominence
        ),
        min_width_bins=(
            arguments.min_width_bins
        ),
    )

    analyse_image(
        image_path=arguments.image,
        results_root=arguments.results,
        config=config,
    )


if __name__ == "__main__":
    main()