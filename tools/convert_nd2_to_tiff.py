import argparse
import os

import bioio_nd2
import ome_types
from bioio import BioImage
from bioio_ome_tiff.writers import OmeTiffWriter
from joblib import Parallel
from joblib import delayed
from ome_types.model import Image
from ome_types.model import Pixels
from tqdm import tqdm


def get_args() -> argparse.Namespace:
    """
    Parses the command-line arguments and returns them as a namespace object.

    Returns:
        argparse.Namespace: The namespace object containing the parsed arguments.
    """
    # Create a parser and set the formatter class to ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(
        description="Convert ND2 files to OME-TIFF format while retaining metadata.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Add the arguments to the parser
    parser.add_argument(
        "--input-dir",
        dest="input_dir",
        type=str,
        required=True,
        help="Path to the input directory",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        type=str,
        required=True,
        help="Path to the output directory",
    )
    parser.add_argument(
        "--njobs",
        dest="njobs",
        type=int,
        default=4,
        help="Number of parallel jobs to run. Kept low by default to avoid saturating shared storage (-1 uses all available cores)",
    )

    # Parse the arguments and return the resulting namespace object
    return parser.parse_args()


def convert_nd2_to_tiff(input_path, output_dir):
    output_filename = os.path.basename(input_path).replace(".nd2", ".ome.tiff")
    output_path = os.path.join(output_dir, output_filename)

    if os.path.exists(output_path):
        print(f"File {output_path} already exists, skipping conversion.")
        return

    img = BioImage(input_path, reader=bioio_nd2.Reader)
    instrument = img.metadata.instruments
    old_pixels = img.metadata.images[0].pixels

    new_pixels = Pixels(
        size_x=old_pixels.size_x,
        size_y=old_pixels.size_y,
        size_c=old_pixels.size_c,
        size_t=old_pixels.size_t,
        size_z=old_pixels.size_z,
        dimension_order="XYCZT",
        physical_size_x=old_pixels.physical_size_x,
        physical_size_y=old_pixels.physical_size_y,
        id=0,
        type=old_pixels.type,
        channels=old_pixels.channels,
        tiff_data_blocks=[{}],
    )

    image = Image(pixels=new_pixels)
    image.acquisition_date = img.metadata.images[0].acquisition_date
    ome = ome_types.OME(images=[image], instruments=instrument)

    OmeTiffWriter.save(
        img.get_image_data("TZCYX"),
        output_path,
        dim_order="TZCYX",
        ome_xml=ome,
        tifffile_kwargs={
            "compression": "zlib",
            "compressionargs": {"level": 8},
        },
    )


if __name__ == "__main__":
    args = get_args()
    input_dir = args.input_dir
    output_dir = args.output_dir
    n_jobs = args.njobs

    os.makedirs(output_dir, exist_ok=True)

    nd2_files = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith(".nd2")
    ]

    Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(convert_nd2_to_tiff)(f, output_dir) for f in tqdm(nd2_files)
    )
