import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import map_coordinates


# ============================================================
# SETTINGS
# ============================================================

ROI_FRACTION = 0.25
OVERLAP = 0.50
MAX_FREQUENCY = 0.50
NUMBER_OF_ANGLES = 360

LOW_CUTOFF = 0.03
HIGH_CUTOFF = 0.35

# The paper excludes DC and exceptionally low frequencies from noise,
# but does not report an exact threshold. Keep this explicit/editable.
NOISE_MIN_FREQUENCY = 0.01


# ============================================================
# IMAGE AND ROI HANDLING
# ============================================================


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one 2-D TIFF and preserve its original data type."""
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
        raise ValueError("Image contains no usable intensity variation.")

    return original, image_float


def calculate_positions(length: int, roi_length: int, overlap: float) -> list[int]:
    """Calculate ROI start positions along one image axis."""
    step = max(1, int(round(roi_length * (1.0 - overlap))))
    positions = list(range(0, length - roi_length + 1, step))

    if not positions:
        raise ValueError("The calculated ROI is larger than the image.")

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
    """Yield ROI number, position, original ROI, and float ROI."""
    image_height, image_width = image_float.shape

    roi_height = max(8, int(round(image_height * roi_fraction)))
    roi_width = max(8, int(round(image_width * roi_fraction)))

    y_positions = calculate_positions(image_height, roi_height, overlap)
    x_positions = calculate_positions(image_width, roi_width, overlap)

    roi_number = 1
    for y in y_positions:
        for x in x_positions:
            original_roi = original[y:y + roi_height, x:x + roi_width]
            float_roi = image_float[y:y + roi_height, x:x + roi_width]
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
    Calculate centred FFT power.

    No mean subtraction and no smoothing/filtering are used:

        raw ROI -> Hann window -> FFT -> fftshift -> |FFT|^2
    """
    roi = np.asarray(roi, dtype=np.float64)
    windowed_roi = roi * create_hann_window(roi.shape)
    fft_result = np.fft.fftshift(np.fft.fft2(windowed_roi))
    return np.abs(fft_result) ** 2


# ============================================================
# POLAR TRANSFORM OF THE AVERAGED FFT ONLY
# ============================================================


def polar_transform(
    average_power: np.ndarray,
    max_frequency: float = 0.5,
    number_of_angles: int = 360,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resample the averaged centred FFT power into polar coordinates.

    Returns
    -------
    frequency:
        Radial spatial frequency in cycles/pixel.
    angles:
        Sampled angles in radians.
    polar_power:
        Shape = (number_of_angles, number_of_radii).

    Note
    ----
    The article states that a pseudo-polar transform was used, but does not
    provide the exact implementation. This is an interpolation-based polar
    resampling that follows the same stated processing order and avoids
    radial-bin averaging.
    """
    height, width = average_power.shape
    centre_y = (height - 1) / 2.0
    centre_x = (width - 1) / 2.0

    min_size = min(height, width)
    max_radius_pixels = min_size / 2.0
    number_of_radii = int(np.floor(max_radius_pixels)) + 1

    radii_pixels = np.linspace(0.0, max_radius_pixels, number_of_radii)
    frequency = radii_pixels / min_size

    if frequency[-1] > 0:
        frequency *= max_frequency / frequency[-1]
        radii_pixels = frequency * min_size

    angles = np.linspace(0.0, 2.0 * np.pi, number_of_angles, endpoint=False)

    radius_grid, angle_grid = np.meshgrid(
        radii_pixels,
        angles,
        indexing="xy",
    )

    x_coordinates = centre_x + radius_grid * np.cos(angle_grid)
    y_coordinates = centre_y + radius_grid * np.sin(angle_grid)

    polar_power = map_coordinates(
        average_power,
        [y_coordinates, x_coordinates],
        order=1,
        mode="nearest",
        prefilter=False,
    )

    return frequency, angles, polar_power


def angular_average(polar_power: np.ndarray) -> np.ndarray:
    """Average the polar FFT power over all angles."""
    return np.mean(polar_power, axis=0)


# ============================================================
# DIFFERENTIATION AND SNR
# ============================================================


def differentiate_profile(
    frequency: np.ndarray,
    profile: np.ndarray,
) -> np.ndarray:
    """Differentiate the angular-mean power profile."""
    return np.gradient(profile, frequency)


def calculate_snr(
    frequency: np.ndarray,
    differentiated_power: np.ndarray,
    low_cutoff: float,
    high_cutoff: float,
    noise_min_frequency: float,
) -> tuple[float, float, float]:
    """Calculate mean absolute differentiated signal/noise and SNR in dB."""
    signal_mask = (
        (frequency >= low_cutoff)
        & (frequency <= high_cutoff)
    )

    noise_mask = (
        (frequency >= noise_min_frequency)
        & (
            (frequency < low_cutoff)
            | (frequency > high_cutoff)
        )
    )

    if not np.any(signal_mask):
        raise ValueError("No samples fall inside the signal range.")
    if not np.any(noise_mask):
        raise ValueError("No samples fall inside the noise range.")

    signal_value = float(np.mean(np.abs(differentiated_power[signal_mask])))
    noise_value = float(np.mean(np.abs(differentiated_power[noise_mask])))

    if noise_value <= 0:
        snr_db = np.inf
    else:
        snr_db = float(10.0 * np.log10(signal_value / noise_value))

    return signal_value, noise_value, snr_db


# ============================================================
# DISPLAY AND SAVING
# ============================================================


def power_to_uint16(power: np.ndarray) -> np.ndarray:
    """Convert power to a display-ready uint16 TIFF using log scaling."""
    display = np.log1p(power)
    low, high = np.percentile(display, [1.0, 99.8])

    if high <= low:
        return np.zeros(display.shape, dtype=np.uint16)

    display = np.clip((display - low) / (high - low), 0.0, 1.0)
    return np.round(display * 65535).astype(np.uint16)


def normalize_for_plot(profile: np.ndarray) -> np.ndarray:
    """Normalize for display only; calculations use raw values."""
    maximum = float(np.max(profile))
    if maximum <= 0:
        raise ValueError("Profile maximum is not positive.")
    return profile / maximum


def save_average_fft_plot(path: Path, average_power: np.ndarray) -> None:
    figure, axis = plt.subplots(figsize=(7, 7))
    axis.imshow(np.log1p(average_power), cmap="gray")
    axis.set_title("Average 2-D FFT power")
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_polar_plot(path: Path, polar_power: np.ndarray) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.imshow(
        np.log1p(polar_power),
        cmap="gray",
        aspect="auto",
        origin="lower",
        extent=[0.0, MAX_FREQUENCY, 0.0, 360.0],
    )
    axis.set_xlabel("Spatial frequency (cycles/pixel)")
    axis.set_ylabel("Angle (degrees)")
    axis.set_title("Polar transform of the averaged FFT power")
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_profile_csv(
    path: Path,
    frequency: np.ndarray,
    profile: np.ndarray,
    derivative: np.ndarray,
) -> None:
    dataframe = pd.DataFrame(
        {
            "frequency_cycles_per_pixel": frequency,
            "spacing_pixels": np.where(frequency > 0, 1.0 / frequency, np.nan),
            "angular_mean_fft_power": profile,
            "d_power_d_frequency": derivative,
            "absolute_d_power_d_frequency": np.abs(derivative),
        }
    )
    dataframe.to_csv(path, index=False)


def save_profile_plots(
    output_folder: Path,
    frequency: np.ndarray,
    profile: np.ndarray,
    derivative: np.ndarray,
    number_of_rois: int,
    snr_db: float,
) -> None:
    normalized_profile = normalize_for_plot(profile)
    normalized_derivative = np.gradient(normalized_profile, frequency)

    # Power profile after polar transform and angular averaging.
    figure, axis = plt.subplots(figsize=(11, 6.5))
    axis.plot(frequency, normalized_profile, linewidth=2.0)
    axis.axvline(LOW_CUTOFF, linestyle="--", linewidth=1.3)
    axis.axvline(HIGH_CUTOFF, linestyle="--", linewidth=1.3)
    axis.axvspan(LOW_CUTOFF, HIGH_CUTOFF, alpha=0.10)
    axis.set_xlim(0.0, MAX_FREQUENCY)
    axis.set_xlabel("Normalized spatial frequency (cycles/pixel)")
    axis.set_ylabel("Normalized signal power")
    axis.set_title(f"Angular-mean profile from {number_of_rois} averaged ROI FFTs")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_folder / "average_profile_G.png", dpi=220)
    plt.close(figure)

    # Differentiated profile.
    figure, axis = plt.subplots(figsize=(11, 6.5))
    axis.plot(frequency, normalized_derivative, linewidth=2.0)
    axis.axhline(0.0, linewidth=1.0)
    axis.axvline(LOW_CUTOFF, linestyle="--", linewidth=1.3)
    axis.axvline(HIGH_CUTOFF, linestyle="--", linewidth=1.3)
    axis.axvspan(LOW_CUTOFF, HIGH_CUTOFF, alpha=0.10, label="Signal range")
    axis.set_xlim(0.0, MAX_FREQUENCY)
    axis.set_xlabel("Normalized spatial frequency (cycles/pixel)")
    axis.set_ylabel("Change in normalized signal power")
    axis.set_title(f"Differentiated profile (SNR = {snr_db:.2f} dB)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_folder / "average_derivative_H.png", dpi=220)
    plt.close(figure)

    # Combined figure.
    figure, axes = plt.subplots(2, 1, figsize=(11, 11), sharex=True)

    axes[0].plot(frequency, normalized_profile, linewidth=2.0)
    axes[0].axvline(LOW_CUTOFF, linestyle="--")
    axes[0].axvline(HIGH_CUTOFF, linestyle="--")
    axes[0].axvspan(LOW_CUTOFF, HIGH_CUTOFF, alpha=0.10)
    axes[0].set_ylabel("Normalized signal power")
    axes[0].set_title("Angular-mean FFT power")
    axes[0].grid(alpha=0.25)

    axes[1].plot(frequency, normalized_derivative, linewidth=2.0)
    axes[1].axhline(0.0, linewidth=1.0)
    axes[1].axvline(LOW_CUTOFF, linestyle="--")
    axes[1].axvline(HIGH_CUTOFF, linestyle="--")
    axes[1].axvspan(LOW_CUTOFF, HIGH_CUTOFF, alpha=0.10)
    axes[1].set_xlabel("Normalized spatial frequency (cycles/pixel)")
    axes[1].set_ylabel("Change in normalized signal power")
    axes[1].set_title(f"Differentiated profile; SNR = {snr_db:.2f} dB")
    axes[1].grid(alpha=0.25)
    axes[1].set_xlim(0.0, MAX_FREQUENCY)

    figure.suptitle(f"Paper-order pipeline using {number_of_rois} ROIs")
    figure.tight_layout()
    figure.savefig(output_folder / "average_profile_and_derivative.png", dpi=220)
    plt.close(figure)


# ============================================================
# MAIN PIPELINE
# ============================================================


def process_image(image_path: Path, results_root: Path) -> Path:
    original, image_float = load_image(image_path)
    image_name = image_path.stem

    image_output = results_root / image_name
    roi_root = image_output / "ROIs"
    average_root = image_output / "Average"

    roi_root.mkdir(parents=True, exist_ok=True)
    average_root.mkdir(parents=True, exist_ok=True)

    roi_locations: list[dict[str, int | str]] = []
    power_spectra: list[np.ndarray] = []

    for roi_number, x, y, original_roi, float_roi in extract_rois(
        original,
        image_float,
        ROI_FRACTION,
        OVERLAP,
    ):
        roi_name = f"{image_name}{roi_number}"
        roi_folder = roi_root / roi_name
        roi_folder.mkdir(parents=True, exist_ok=True)

        # Save ROI in its original TIFF data type.
        tifffile.imwrite(roi_folder / f"{roi_name}.tif", original_roi)

        # Compute and save this ROI's FFT power only.
        power_spectrum = compute_power_spectrum(float_roi)
        power_spectra.append(power_spectrum)

        np.save(roi_folder / f"{roi_name}_FFT_power.npy", power_spectrum)
        tifffile.imwrite(
            roi_folder / f"{roi_name}_FFT.tif",
            power_to_uint16(power_spectrum),
        )

        roi_locations.append(
            {
                "roi_number": roi_number,
                "roi_name": roi_name,
                "x": x,
                "y": y,
                "width": int(original_roi.shape[1]),
                "height": int(original_roi.shape[0]),
            }
        )

    if not power_spectra:
        raise RuntimeError("No ROIs were extracted.")

    pd.DataFrame(roi_locations).to_csv(
        image_output / "roi_positions.csv",
        index=False,
    )

    # Average all 2-D ROI FFT power spectra first.
    average_power = np.mean(np.stack(power_spectra, axis=0), axis=0)

    np.save(average_root / "average_FFT_power.npy", average_power)
    tifffile.imwrite(
        average_root / "average_FFT.tif",
        power_to_uint16(average_power),
    )
    save_average_fft_plot(
        average_root / "average_FFT.png",
        average_power,
    )

    # Convert only the averaged FFT power to polar coordinates.
    frequency, angles, average_polar_power = polar_transform(
        average_power,
        max_frequency=MAX_FREQUENCY,
        number_of_angles=NUMBER_OF_ANGLES,
    )

    np.save(average_root / "average_polar_power.npy", average_polar_power)
    tifffile.imwrite(
        average_root / "average_polar_FFT.tif",
        power_to_uint16(average_polar_power),
    )
    save_polar_plot(
        average_root / "average_polar_FFT.png",
        average_polar_power,
    )

    # Angular average and differentiation.
    average_profile = angular_average(average_polar_power)
    derivative = differentiate_profile(frequency, average_profile)

    signal_value, noise_value, snr_db = calculate_snr(
        frequency,
        derivative,
        LOW_CUTOFF,
        HIGH_CUTOFF,
        NOISE_MIN_FREQUENCY,
    )

    save_profile_csv(
        average_root / "average_profile.csv",
        frequency,
        average_profile,
        derivative,
    )

    save_profile_plots(
        average_root,
        frequency,
        average_profile,
        derivative,
        len(power_spectra),
        snr_db,
    )

    pd.DataFrame(
        [
            {
                "number_of_rois": len(power_spectra),
                "roi_fraction": ROI_FRACTION,
                "overlap": OVERLAP,
                "number_of_angles": NUMBER_OF_ANGLES,
                "low_cutoff_cycles_per_pixel": LOW_CUTOFF,
                "high_cutoff_cycles_per_pixel": HIGH_CUTOFF,
                "noise_min_frequency": NOISE_MIN_FREQUENCY,
                "signal_mean_absolute_derivative": signal_value,
                "noise_mean_absolute_derivative": noise_value,
                "snr_db": snr_db,
                "mean_subtraction_applied": False,
                "smoothing_or_filter_applied": False,
                "polar_transform_applied_to_each_roi": False,
                "polar_transform_applied_after_fft_averaging": True,
            }
        ]
    ).to_csv(average_root / "summary.csv", index=False)

    print(f"Processed image: {image_path}")
    print(f"ROIs processed: {len(power_spectra)}")
    print(f"Signal value: {signal_value:.6g}")
    print(f"Noise value: {noise_value:.6g}")
    print(f"SNR: {snr_db:.3f} dB")
    print(f"Results saved to: {image_output.resolve()}")

    return image_output


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "AOSLO image-quality pipeline: ROI FFT powers are averaged first, "
            "then one polar transform and angular average are performed."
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
        help="Root output directory. Default: ./results",
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    process_image(arguments.image, arguments.results)


if __name__ == "__main__":
    main()