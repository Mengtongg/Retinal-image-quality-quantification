import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter1d


# ============================================================
# SETTINGS
# ============================================================

ROI_FRACTION = 0.25       # ROI side length = 25% of image side length
OVERLAP = 0.50            # 50% overlap between neighbouring ROIs
MAX_FREQUENCY = 0.50      # Nyquist frequency, cycles/pixel
SMOOTH_SIGMA = 1.5        # smoothing strength in profile bins

# Optional reference lines shown on the final average plot.
# Set either value to None to remove that line.
LOW_CUTOFF = 0.03
HIGH_CUTOFF = 0.35


# ============================================================
# IMAGE LOADING
# ============================================================


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one 2-D TIFF and retain both original and float copies."""
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    original = tifffile.imread(path)

    if original.ndim != 2:
        raise ValueError(
            f"Expected one 2-D TIFF image, but received shape {original.shape}."
        )

    image_float = original.astype(np.float64)

    if not np.all(np.isfinite(image_float)):
        raise ValueError("Image contains NaN or infinite values.")

    if image_float.max() <= image_float.min():
        raise ValueError("Image contains no intensity variation.")

    return original, image_float


# ============================================================
# ROI EXTRACTION
# ============================================================


def calculate_positions(length: int, roi_length: int, overlap: float) -> list[int]:
    """Calculate overlapping ROI start positions along one axis."""
    step = max(1, int(round(roi_length * (1.0 - overlap))))
    positions = list(range(0, length - roi_length + 1, step))

    if not positions:
        raise ValueError("Calculated ROI is larger than the image.")

    # Include the final image edge when the regular step does not land on it.
    final_position = length - roi_length
    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def extract_rois(
    original: np.ndarray,
    image_float: np.ndarray,
    roi_fraction: float,
    overlap: float,
):
    """Yield ROI number, coordinates, original ROI, and float ROI."""
    height, width = image_float.shape

    roi_height = max(8, int(round(height * roi_fraction)))
    roi_width = max(8, int(round(width * roi_fraction)))

    y_positions = calculate_positions(height, roi_height, overlap)
    x_positions = calculate_positions(width, roi_width, overlap)

    roi_number = 1

    for y in y_positions:
        for x in x_positions:
            original_roi = original[
                y:y + roi_height,
                x:x + roi_width,
            ]

            float_roi = image_float[
                y:y + roi_height,
                x:x + roi_width,
            ]

            yield roi_number, x, y, original_roi, float_roi
            roi_number += 1


# ============================================================
# FFT PROCESSING
# ============================================================


def create_hann_window(shape: tuple[int, int]) -> np.ndarray:
    """Create a matched 2-D Hann window."""
    height, width = shape
    return np.outer(np.hanning(height), np.hanning(width))


def compute_power_spectrum(roi: np.ndarray) -> np.ndarray:
    """
    Apply the same processing used in the previous code:

        ROI -> subtract mean -> Hann window -> FFT -> shift -> power
    """
    centred_roi = roi - np.mean(roi)
    windowed_roi = centred_roi * create_hann_window(roi.shape)

    fft_result = np.fft.fftshift(np.fft.fft2(windowed_roi))
    power_spectrum = np.abs(fft_result) ** 2

    return power_spectrum


def radial_average(
    power_spectrum: np.ndarray,
    max_frequency: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Angle-average a 2-D FFT power spectrum into a 1-D profile."""
    height, width = power_spectrum.shape

    frequency_y = np.fft.fftshift(np.fft.fftfreq(height))
    frequency_x = np.fft.fftshift(np.fft.fftfreq(width))

    frequency_x_grid, frequency_y_grid = np.meshgrid(
        frequency_x,
        frequency_y,
    )

    radial_frequency = np.sqrt(
        frequency_x_grid**2 + frequency_y_grid**2
    )

    number_of_bins = min(height, width) // 2
    bin_edges = np.linspace(0.0, max_frequency, number_of_bins + 1)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    bin_indices = np.digitize(radial_frequency.ravel(), bin_edges) - 1
    valid = (bin_indices >= 0) & (bin_indices < number_of_bins)

    summed_power = np.bincount(
        bin_indices[valid],
        weights=power_spectrum.ravel()[valid],
        minlength=number_of_bins,
    )

    counts = np.bincount(
        bin_indices[valid],
        minlength=number_of_bins,
    )

    radial_power = np.divide(
        summed_power,
        counts,
        out=np.full(number_of_bins, np.nan, dtype=np.float64),
        where=counts > 0,
    )

    valid_bins = np.isfinite(radial_power)

    return bin_centres[valid_bins], radial_power[valid_bins]


# ============================================================
# DISPLAY AND SAVING
# ============================================================


def fft_to_uint16(power_spectrum: np.ndarray) -> np.ndarray:
    """
    Convert FFT power to a display-ready uint16 TIFF.

    The numerical power spectrum is not modified for analysis. This function
    only creates a viewable image, avoiding an apparently black FFT in Fiji.
    """
    log_power = np.log1p(power_spectrum)

    low, high = np.percentile(log_power, [1.0, 99.8])

    if high <= low:
        return np.zeros(log_power.shape, dtype=np.uint16)

    scaled = np.clip((log_power - low) / (high - low), 0.0, 1.0)
    return np.round(scaled * 65535).astype(np.uint16)


def normalize_profile(profile: np.ndarray) -> np.ndarray:
    """Normalize a profile by its maximum for easier visual comparison."""
    maximum = np.nanmax(profile)

    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("The radial profile cannot be normalized.")

    return profile / maximum


def save_profile_csv(
    output_path: Path,
    frequency: np.ndarray,
    raw_power: np.ndarray,
    normalized_power: np.ndarray,
) -> None:
    """Save the numerical radial profile."""
    spacing_pixels = np.divide(
        1.0,
        frequency,
        out=np.full_like(frequency, np.nan),
        where=frequency > 0,
    )

    data = np.column_stack(
        [frequency, spacing_pixels, raw_power, normalized_power]
    )

    np.savetxt(
        output_path,
        data,
        delimiter=",",
        comments="",
        header=(
            "frequency_cycles_per_pixel,"
            "spacing_pixels,"
            "radial_power,"
            "normalized_radial_power"
        ),
    )


def save_individual_profile_plot(
    output_path: Path,
    roi_name: str,
    frequency: np.ndarray,
    normalized_power: np.ndarray,
) -> None:
    """Save the radial profile plot for one ROI."""
    figure, axis = plt.subplots(figsize=(9, 6))

    axis.plot(frequency, normalized_power, linewidth=1.6)
    axis.set_xlim(0.0, MAX_FREQUENCY)
    axis.set_xlabel("Spatial frequency (cycles/pixel)")
    axis.set_ylabel("Normalized radial power")
    axis.set_title(f"{roi_name}: radial FFT profile")
    axis.grid(True, alpha=0.25)

    major_ticks = np.arange(0.0, MAX_FREQUENCY + 0.001, 0.05)
    minor_ticks = np.arange(0.0, MAX_FREQUENCY + 0.001, 0.01)
    axis.set_xticks(major_ticks)
    axis.set_xticks(minor_ticks, minor=True)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_average_profile_plot(
    output_path: Path,
    frequency: np.ndarray,
    raw_normalized_profile: np.ndarray,
    smooth_profile: np.ndarray,
    number_of_rois: int,
    low_cutoff: float | None,
    high_cutoff: float | None,
) -> None:
    """Save the raw and smoothed profile from the averaged FFT."""
    figure, axis = plt.subplots(figsize=(11, 7))

    axis.plot(
        frequency,
        raw_normalized_profile,
        linewidth=1.0,
        alpha=0.45,
        label="Raw average profile",
    )

    axis.plot(
        frequency,
        smooth_profile,
        linewidth=2.2,
        label="Smoothed average profile",
    )

    axis.set_xlim(0.0, MAX_FREQUENCY)
    axis.set_xlabel("Spatial frequency (cycles/pixel)")
    axis.set_ylabel("Normalized radial power")
    axis.set_title(f"Average radial FFT profile from {number_of_rois} ROIs")
    axis.grid(True, alpha=0.25)

    major_ticks = np.arange(0.0, MAX_FREQUENCY + 0.001, 0.05)
    minor_ticks = np.arange(0.0, MAX_FREQUENCY + 0.001, 0.01)
    axis.set_xticks(major_ticks)
    axis.set_xticks(minor_ticks, minor=True)

    # Add optional frequency-band reference lines.
    if low_cutoff is not None:
        axis.axvline(low_cutoff, linestyle="--", linewidth=1.3)
        axis.text(
            low_cutoff,
            0.97,
            f"  {low_cutoff:.3f} cyc/px\n  {1.0 / low_cutoff:.1f} px",
            transform=axis.get_xaxis_transform(),
            va="top",
        )

    if high_cutoff is not None:
        axis.axvline(high_cutoff, linestyle="--", linewidth=1.3)
        axis.text(
            high_cutoff,
            0.97,
            f"  {high_cutoff:.3f} cyc/px\n  {1.0 / high_cutoff:.1f} px",
            transform=axis.get_xaxis_transform(),
            va="top",
        )

    if low_cutoff is not None and high_cutoff is not None:
        axis.axvspan(low_cutoff, high_cutoff, alpha=0.08)

    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


# ============================================================
# COMPLETE PIPELINE
# ============================================================


def analyse_image(
    image_path: Path,
    results_root: Path,
    roi_fraction: float,
    overlap: float,
    smooth_sigma: float,
) -> Path:
    """Process one TIFF image and save all individual and average results."""
    if not 0 < roi_fraction <= 1:
        raise ValueError("roi_fraction must be between 0 and 1.")

    if not 0 <= overlap < 1:
        raise ValueError("overlap must be between 0 and 1.")

    if smooth_sigma < 0:
        raise ValueError("smooth_sigma cannot be negative.")

    original, image_float = load_image(image_path)
    image_name = image_path.stem

    image_output = results_root / image_name
    roi_output = image_output / "ROIs"
    average_output = image_output / "Average"

    roi_output.mkdir(parents=True, exist_ok=True)
    average_output.mkdir(parents=True, exist_ok=True)

    all_power_spectra: list[np.ndarray] = []
    roi_positions: list[tuple[int, int, int, int, int]] = []

    for roi_number, x, y, original_roi, float_roi in extract_rois(
        original,
        image_float,
        roi_fraction,
        overlap,
    ):
        roi_name = f"{image_name}{roi_number}"
        current_folder = roi_output / roi_name
        current_folder.mkdir(exist_ok=True)

        # Calculate this ROI's FFT and radial profile.
        power_spectrum = compute_power_spectrum(float_roi)
        frequency, radial_power = radial_average(
            power_spectrum,
            MAX_FREQUENCY,
        )
        normalized_profile = normalize_profile(radial_power)

        all_power_spectra.append(power_spectrum)

        # Save the ROI using exactly the original TIFF data type.
        tifffile.imwrite(
            current_folder / f"{roi_name}.tif",
            original_roi,
        )

        # Save a display-ready FFT TIFF.
        tifffile.imwrite(
            current_folder / f"{roi_name}_FFT.tif",
            fft_to_uint16(power_spectrum),
        )

        # Save this ROI's profile data and plot.
        save_profile_csv(
            current_folder / f"{roi_name}_profile.csv",
            frequency,
            radial_power,
            normalized_profile,
        )

        save_individual_profile_plot(
            current_folder / f"{roi_name}_profile.png",
            roi_name,
            frequency,
            normalized_profile,
        )

        roi_positions.append(
            (roi_number, x, y, original_roi.shape[1], original_roi.shape[0])
        )

        print(f"Saved {roi_name}")

    if not all_power_spectra:
        raise RuntimeError("No ROIs were extracted.")

    # --------------------------------------------------------
    # Average the 2-D power spectra FIRST, following Welch's method.
    # --------------------------------------------------------
    average_power_spectrum = np.mean(
        np.stack(all_power_spectra, axis=0),
        axis=0,
    )

    average_frequency, average_radial_power = radial_average(
        average_power_spectrum,
        MAX_FREQUENCY,
    )

    average_normalized_profile = normalize_profile(average_radial_power)

    if smooth_sigma == 0:
        smooth_average_profile = average_normalized_profile.copy()
    else:
        smooth_average_profile = gaussian_filter1d(
            average_normalized_profile,
            sigma=smooth_sigma,
        )

    # Save the display-ready averaged FFT.
    tifffile.imwrite(
        average_output / "average_FFT.tif",
        fft_to_uint16(average_power_spectrum),
    )

    # Save raw average power as NumPy data, preserving its numerical values.
    np.save(
        average_output / "average_FFT_power.npy",
        average_power_spectrum,
    )

    spacing_pixels = np.divide(
        1.0,
        average_frequency,
        out=np.full_like(average_frequency, np.nan),
        where=average_frequency > 0,
    )

    average_table = np.column_stack(
        [
            average_frequency,
            spacing_pixels,
            average_radial_power,
            average_normalized_profile,
            smooth_average_profile,
        ]
    )

    np.savetxt(
        average_output / "average_profile.csv",
        average_table,
        delimiter=",",
        comments="",
        header=(
            "frequency_cycles_per_pixel,"
            "spacing_pixels,"
            "average_radial_power,"
            "normalized_average_power,"
            "smoothed_normalized_average_power"
        ),
    )

    save_average_profile_plot(
        average_output / "average_profile.png",
        average_frequency,
        average_normalized_profile,
        smooth_average_profile,
        len(all_power_spectra),
        LOW_CUTOFF,
        HIGH_CUTOFF,
    )

    np.savetxt(
        image_output / "roi_positions.csv",
        np.asarray(roi_positions, dtype=int),
        delimiter=",",
        comments="",
        header="roi_number,x,y,width,height",
        fmt="%d",
    )

    print("\nFinished.")
    print(f"Number of ROIs: {len(all_power_spectra)}")
    print(f"Results: {image_output.resolve()}")

    return image_output


# ============================================================
# COMMAND LINE
# ============================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Save each ROI, FFT and profile, then average all ROI FFT power spectra."
        )
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to one 2-D TIFF image.",
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="Output root folder. Default: results",
    )

    parser.add_argument(
        "--roi-fraction",
        type=float,
        default=ROI_FRACTION,
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=OVERLAP,
    )

    parser.add_argument(
        "--smooth-sigma",
        type=float,
        default=SMOOTH_SIGMA,
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    analyse_image(
        image_path=args.image,
        results_root=args.results,
        roi_fraction=args.roi_fraction,
        overlap=args.overlap,
        smooth_sigma=args.smooth_sigma,
    )


if __name__ == "__main__":
    main()